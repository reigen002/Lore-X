import asyncio
from datetime import datetime
import logging
import os

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, JSONResponse
from pydantic import BaseModel

from rpgagents.access import AccessPolicy
from rpgagents.answers import Outcome, Route, SearchAnswer, followup_query
from rpgagents.conversation_store import ConversationStore, ConversationNotFound, GameMismatch
from rpgagents.game_detection import GameDetector, GameState
from rpgagents.input_validation import RequiredText
from rpgagents.main import search_answer
from rpgagents.runtime import ConversationBusy, SearchBusy, conversation_slot, search_slot
from rpgagents.tools.search_pipeline import search_request

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RPG_API")

app = FastAPI(
    title="RPG Gaming Assistant API",
    description="High-performance SaaS API for RPG Game Guides",
    version="2.0.0"
)

access = AccessPolicy()
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(access.origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
    expose_headers=["X-LoreX-Request-ID"],
)

conversation_store = ConversationStore()
game_detector = GameDetector()


@app.get("/games/active", response_model=GameState)
async def active_game(request: Request, response: Response, after: int | None = None,
                      owner: str = Depends(access.owner)):
    """Read this PC's selected game, optionally waiting up to 15 seconds for a change."""
    access.require_local(request, local_origin=True)
    response.headers["Cache-Control"] = "no-store"
    state = await run_in_threadpool(game_detector.current)
    for _ in range(15):
        if state.revision != after or state.status in ("disabled", "unsupported") or await request.is_disconnected():
            break
        await asyncio.sleep(1)
        state = await run_in_threadpool(game_detector.current)
    return state


@app.exception_handler(SearchBusy)
async def busy_response(request, exc):
    if isinstance(exc, ConversationBusy):
        return JSONResponse({"detail": "This chat is already answering a question."}, status_code=409,
                            headers={"Retry-After": "1"})
    return JSONResponse({"detail": "All search slots are busy. Try again shortly."}, status_code=503,
                        headers={"Retry-After": "1"})


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


class QueryRequest(BaseModel):
    game_name: RequiredText
    query: RequiredText

class AnswerDetails(BaseModel):
    outcome: Outcome | None = None
    route: Route | None = None
    retry_after_seconds: int | None = None


def answer_details(answer: SearchAnswer, details: bool):
    logger.info("Search outcome=%s route=%s", answer.outcome, answer.route)
    if not details:
        return {}
    return {"outcome": answer.outcome, "route": answer.route, "retry_after_seconds": answer.retry_after_seconds}


def answer_text(text, outcome, details):
    # Older clients match the original error string. Detailed clients get a
    # retrieval-specific explanation, including when reopening older turns.
    if details and outcome == "retrieval_failure":
        return "Search temporarily unavailable. Please try again later."
    return text


class QueryResponse(AnswerDetails):
    game: str
    query: str
    result: str
    timestamp: str


class ConversationCreateRequest(BaseModel):
    game_name: RequiredText
    title: str | None = None


class ConversationResponse(BaseModel):
    id: str
    game_name: str
    title: str
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    outcome: Outcome | None = None
    route: Route | None = None
    created_at: str


class ChatRequest(BaseModel):
    game_name: RequiredText
    message: RequiredText
    conversation_id: str | None = None


class ChatResponse(AnswerDetails):
    conversation_id: str
    game_name: str
    answer: str
    timestamp: str

@app.get("/health")
def health_check():
    result = {"status": "online", "model": "groq/qwen/qwen3.8-27b", "version": "2.0.0"}
    if access.tokens:
        result["auth_required"] = True
    return result


@app.get("/widget")
def get_widget():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    widget_path = os.path.join(base_dir, "static", "game_slidebar.html")

    if not os.path.exists(widget_path):
        raise HTTPException(status_code=404, detail="Widget not found")

    return FileResponse(widget_path)

@app.post("/ask", response_model=QueryResponse, response_model_exclude_none=True)
def ask_question(request: QueryRequest, response: Response, details: bool = False, owner: str = Depends(access.owner)):
    """
    Submit a game guide request and return the result synchronously.
    """
    try:
        with search_request(response), search_slot():
            result = search_answer(request.game_name, request.query)
        return QueryResponse(
            game=request.game_name,
            query=request.query,
            result=answer_text(result.text, result.outcome, details),
            **answer_details(result, details),
            timestamp=datetime.now().isoformat()
        )
    except SearchBusy:
        raise
    except Exception:
        logger.exception("Error processing query")
        raise HTTPException(status_code=500, detail="Unable to process your request. Please try again later.") from None


@app.post("/conversations", response_model=ConversationResponse)
def create_conversation(request: ConversationCreateRequest, owner: str = Depends(access.owner)):
    conversation_id = conversation_store.create_or_get_conversation(
        game_name=request.game_name,
        title=request.title,
        owner=owner,
    )
    convo = conversation_store.get_conversation(conversation_id, owner=owner)
    if convo is None:
        raise HTTPException(status_code=500, detail="Unable to create conversation")
    return convo


@app.get("/conversations", response_model=list[ConversationResponse])
def list_conversations(game_name: str | None = None, owner: str = Depends(access.owner)):
    return conversation_store.list_conversations(game_name=game_name, owner=owner)


@app.get("/conversations/{conversation_id}", response_model=ConversationResponse)
def get_conversation(conversation_id: str, owner: str = Depends(access.owner)):
    convo = conversation_store.get_conversation(conversation_id, owner=owner)
    if convo is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return convo


@app.get("/conversations/{conversation_id}/messages", response_model=list[MessageResponse], response_model_exclude_none=True)
def get_conversation_messages(conversation_id: str, details: bool = False, owner: str = Depends(access.owner)):
    convo = conversation_store.get_conversation(conversation_id, owner=owner)
    if convo is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = conversation_store.get_messages(conversation_id, owner=owner, details=details)
    if details:
        for message in messages:
            message["content"] = answer_text(message["content"], message.get("outcome"), True)
    return messages


@app.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
def chat(request: ChatRequest, response: Response, details: bool = False, owner: str = Depends(access.owner)):
    with search_request(response), search_slot():
        return _chat(request, details, owner)


def _chat(request, details, owner):
    try:
        conversation_id = conversation_store.create_or_get_conversation(
            game_name=request.game_name,
            conversation_id=request.conversation_id,
            title=f"{request.game_name} chat",
            owner=owner,
        )
        with conversation_slot(conversation_id):
            topic = conversation_store.last_topic(conversation_id, owner=owner) if request.conversation_id else None
            conversation_store.add_message(conversation_id, "user", request.message, owner=owner)
            answer = search_answer(request.game_name, followup_query(request.message, topic))
            conversation_store.add_message(conversation_id, "assistant", answer.text, owner=owner, answer=answer)

        return ChatResponse(
            conversation_id=conversation_id,
            game_name=request.game_name,
            answer=answer_text(answer.text, answer.outcome, details),
            **answer_details(answer, details),
            timestamp=datetime.now().isoformat(),
        )
    except SearchBusy:
        raise
    except GameMismatch:
        raise HTTPException(409, "Start a new conversation for this game") from None
    except ConversationNotFound:
        raise HTTPException(404, "Conversation not found") from None
    except Exception:
        logger.exception("Error processing chat")
        raise HTTPException(status_code=500, detail="Unable to process your request. Please try again later.") from None



if __name__ == "__main__":
    import uvicorn
    # Allow running directly for testing
    uvicorn.run(app, host="0.0.0.0", port=8000)
