"""A tool: its schema, argument validation and the error boundary."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, ValidationError

from developer_agent.tools.output import truncate

logger = logging.getLogger(__name__)


class ToolArgs(BaseModel):
    """Base class for tool arguments. Subclasses define the JSON Schema of a tool."""

    model_config = ConfigDict(extra="forbid", strict=True)


class ToolError(Exception):
    """A failure the model can act on. The message is sent to the model."""


@dataclass(frozen=True)
class ToolResult:
    output: str
    ok: bool


@dataclass(frozen=True)
class Tool[A: ToolArgs]:
    name: str
    description: str
    """One line for the catalog."""
    args_model: type[A]
    handler: Callable[[A], str]
    core: bool = False
    narrow_hint: str = "ask for less data"
    """How to get the rest of a truncated output."""

    def schema_json(self) -> str:
        """JSON Schema of the arguments; the same bytes on every call."""
        return json.dumps(self.args_model.model_json_schema(), sort_keys=True)

    def run(self, arguments: object, max_output_bytes: int) -> ToolResult:
        """Validate and execute. Never raises for a failure of the tool itself."""
        try:
            result = ToolResult(self.handler(self.args_model.model_validate(arguments)), ok=True)
        except ValidationError as error:
            result = ToolResult(self._describe(error), ok=False)
        except ToolError as error:
            result = ToolResult(str(error), ok=False)
        except OSError as error:
            details = f"{error.strerror}: {error.filename}" if error.strerror else str(error)
            result = ToolResult(f"{type(error).__name__}: {details}", ok=False)
        except Exception as error:
            # The boundary: a bug in a tool must not stop the agent loop
            logger.exception("Tool %s failed", self.name)
            result = ToolResult(
                f"Tool {self.name} failed with an internal error: {type(error).__name__}: {error}",
                ok=False,
            )
        return ToolResult(truncate(result.output, max_output_bytes, self.narrow_hint), result.ok)

    def _describe(self, error: ValidationError) -> str:
        problems = [
            f"{'.'.join(map(str, item['loc'])) or 'arguments'}: {item['msg']}"
            for item in error.errors()
        ]
        return f"Invalid arguments for {self.name}:\n" + "\n".join(problems)
