"""Pydantic models for structured output and LangGraph state definitions."""

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


# -- Structured output models (orchestrator → workers) ---------------------


class Subtask(BaseModel):
    """A single subtask produced by the orchestrator."""

    description: str = Field(description="What the worker should accomplish")
    needs_fetch: bool = Field(
        default=False, description="Whether this subtask needs web fetching"
    )
    needs_filesystem: bool = Field(
        default=False, description="Whether this subtask needs filesystem access"
    )


class Plan(BaseModel):
    """The orchestrator's decomposition of a user query into subtasks."""

    subtasks: list[Subtask] = Field(description="Ordered list of subtasks")


# -- LangGraph state schemas -----------------------------------------------


class State(TypedDict):
    """Top-level graph state."""

    query: str
    subtasks: list[Subtask]
    worker_results: Annotated[list[str], operator.add]
    final_answer: str


class WorkerState(TypedDict):
    """State passed to each parallel worker via Send."""

    subtask: Subtask
    worker_results: Annotated[list[str], operator.add]
