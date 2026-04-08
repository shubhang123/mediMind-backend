"""
Pydantic request / response schemas for the API.
"""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    top_chunks: list
    llm_response: str
