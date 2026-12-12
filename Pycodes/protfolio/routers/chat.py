from fastapi import APIRouter, Depends
from pydantic import BaseModel
from routers.auth import get_current_user
import ragpipeline

router = APIRouter(prefix="/chat", tags=["chat"])


class Question(BaseModel):
    question: str


@router.post("/ask")
def ask(body: Question, user: dict = Depends(get_current_user)):
    return ragpipeline.ask(body.question, user["role"])
