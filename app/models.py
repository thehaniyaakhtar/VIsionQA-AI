from pydantic import BaseModel


class ImageRecord(BaseModel):
    id: str
    filename: str
    caption: str
    url: str


class SearchMatch(ImageRecord):
    similarity: float


class SearchResponse(BaseModel):
    matches: list[SearchMatch]


class QuestionResponse(BaseModel):
    question: str
    answer: str
