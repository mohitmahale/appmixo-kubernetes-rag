from fastapi import FastAPI, HTTPException

from src.api.schemas import QuestionRequest, AnswerResponse
from src.rag.chain import generate_answer


app = FastAPI(
    title="Kubernetes Documentation RAG API",
    description="Ask questions about Kubernetes documentation.",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Kubernetes RAG API is running"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):

    try:
        # generate_answer expects a list of {"role": ..., "content": ...}
        chat_history = [
            message.model_dump()
            for message in request.chat_history
        ]

        result = generate_answer(
            question=request.question,
            chat_history=chat_history
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing your question."
        )