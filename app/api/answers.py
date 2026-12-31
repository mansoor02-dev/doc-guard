from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.answering import service
from app.llm.client import (
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    Provider,
)
from app.retrieval import RetrievalMethod


router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    provider: Provider | None = None
    retrieval: RetrievalMethod = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/ask")
def ask(request: AskRequest) -> dict[str, object]:
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Question must not be blank",
        )

    try:
        result = service.answer_question(
            question,
            provider=request.provider,
            retrieval_method=request.retrieval,
            top_k=request.top_k,
        )
    except LLMRateLimitError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
            headers={"Retry-After": "30"},
        ) from error
    except LLMTimeoutError as error:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(error),
        ) from error
    except LLMError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(error),
        ) from error

    return {
        "answer": result.answer,
        "citations": [
            {
                "passage_id": passage.chunk_id,
                "document": passage.document_name,
                "version": passage.version,
                "page": passage.page,
                "text": passage.text,
            }
            for passage in result.citations
        ],
        "conflict": result.conflict,
        "abstained": result.abstained,
        "provider": result.provider,
        "retrieval": result.retrieval_method,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        },
        "metrics": {
            "retrieval_time_ms": result.retrieval_time_ms,
            "generation_time_ms": result.generation_time_ms,
            "total_time_ms": result.total_time_ms,
            "retrieved_passage_count": result.retrieved_passage_count,
            "retrieved_document_count": result.retrieved_document_count,
            "citation_count": result.citation_count,
            "cited_document_count": result.cited_document_count,
        },
    }
