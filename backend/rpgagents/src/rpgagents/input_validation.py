"""Required text accepted by HTTP, MCP and the search tool's input schema."""
from typing import Annotated

from pydantic import StringConstraints


RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
