"""Bounded, local document maintenance; never calls a generation provider."""
import argparse
import json
import logging
from pathlib import Path
import re

from rpgagents.chroma_path import get_chroma_db_path, get_document_registry_path
from rpgagents.tools.document_index import DocumentIndex, canonical_source, normalize_game_id

logger = logging.getLogger(__name__)


def open_index(args):
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    # Existing cached weights only. Maintenance must never trigger a hidden download.
    embedding = SentenceTransformerEmbeddingFunction(
        model_name='all-MiniLM-L6-v2', device='cpu', local_files_only=True)
    client = chromadb.PersistentClient(path=args.chroma, settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection('game_' + normalize_game_id(args.game),
        embedding_function=embedding, metadata={'hnsw:space': 'cosine'})
    return DocumentIndex(get_document_registry_path(args.chroma, args.registry),
                         collection, args.game)


def read_file(path, max_bytes):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError('Input file exceeds operation size bound')
    return path.read_text(encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--chroma', default=get_chroma_db_path())
    parser.add_argument('--registry')
    commands = parser.add_subparsers(dest='command', required=True)
    upsert = commands.add_parser('upsert')
    upsert.add_argument('--source', required=True)
    upsert.add_argument('--file', required=True)
    delete = commands.add_parser('delete')
    delete.add_argument('--source', required=True)
    refresh = commands.add_parser('refresh')
    refresh.add_argument('--manifest', required=True, help='JSON list of source/text/metadata records')
    refresh.add_argument('--delete-missing', action='store_true')
    refresh.add_argument('--max-documents', type=int, default=100)
    reconcile = commands.add_parser('reconcile')
    reconcile.add_argument('--max-documents', type=int, default=100)
    legacy = commands.add_parser('import-legacy', help='Explicitly import existing source chunks into the registry')
    legacy.add_argument('--max-documents', type=int, default=100)
    legacy.add_argument('--dry-run', action='store_true', help='Count eligible sources without publishing documents')
    args = parser.parse_args(argv)
    try:
        # Validate bounded input before opening or mutating either index.
        payload = None
        if args.command == 'upsert':
            payload = read_file(args.file, 4_000_000)
        elif args.command == 'refresh':
            payload = json.loads(read_file(args.manifest, 8_000_000))
        index = open_index(args)
        if args.command == 'upsert':
            result = {'document_id': index.upsert(args.source, payload), 'failed': 0}
        elif args.command == 'delete':
            result = {'deleted': index.delete(args.source), 'failed': 0}
        elif args.command == 'refresh':
            result = index.refresh(payload, max_documents=args.max_documents, delete_missing=args.delete_missing)
        elif args.command == 'reconcile':
            result = index.reconcile(max_documents=args.max_documents)
        else:
            if not 1 <= args.max_documents <= 10000:
                raise ValueError('max_documents must be between 1 and 10000')
            # A source can have at most 1000 chunks. Refuse an oversized legacy
            # snapshot rather than silently importing a partial source.
            count = index.collection.count()
            if count > min(args.max_documents * 1000, 10000):
                raise ValueError('Legacy snapshot exceeds import bound; export smaller source groups first')
            data = index.collection.get(include=['documents', 'metadatas'])
            groups = {}
            temporary = set()
            for key, text, metadata in zip(data['ids'], data['documents'], data['metadatas']):
                if not metadata or not metadata.get('source'):
                    raise ValueError('Legacy source metadata is missing; manual source assignment required')
                if metadata.get('game_id', normalize_game_id(args.game)) != normalize_game_id(args.game):
                    raise ValueError('Legacy snapshot contains another game namespace')
                source = canonical_source(metadata['source'])
                # Preserve authority of updates, pending writes and tombstones.
                # Managed rows are never inputs to legacy reconstruction.
                if metadata.get('document_id') or index.has_source(source):
                    continue
                if metadata.get('content_kind') in ('snippet', 'page_and_snippet'):
                    temporary.add(source)
                    continue
                position = metadata.get('chunk_index')
                if not isinstance(position, int):
                    suffix = re.search(r'_(\d+)$', key)
                    position = int(suffix.group(1)) if suffix else 0
                groups.setdefault(source, []).append((position, key, text))
            for source in temporary:
                groups.pop(source, None)
            if len(groups) > args.max_documents:
                raise ValueError('Legacy sources exceed max_documents')
            payload = [{'source': source, 'text': '\n\n'.join(item[2] for item in sorted(chunks))}
                       for source, chunks in sorted(groups.items())]
            if args.dry_run:
                result = {'dry_run': True, 'eligible_sources': len(payload)}
            else:
                result = index.refresh(payload, max_documents=args.max_documents, only_unknown=True)
            result['skipped_temporary_sources'] = len(temporary)
            result['legacy_rows_preserved'] = count
        print(json.dumps(result, ensure_ascii=False))
        return int(bool(result.get('failed')))
    except Exception as exc:
        logger.error('Document maintenance failed: %s', type(exc).__name__)
        print(json.dumps({'failed': 1, 'error': type(exc).__name__}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
