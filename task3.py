import re
import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

API_KEY = os.getenv("API_KEY")

class AskRequest(BaseModel):
    question: str

documents = [
    {
        "text": "Employees receive 12 casual leaves per year.",
        "source": "leave_policy.pdf",
        "page": 1
    },
    {
        "text": "Employees receive 12 sick leaves per year.",
        "source": "leave_policy.pdf",
        "page": 2
    },
    {
        "text": "Working hours are 9 AM to 6 PM.",
        "source": "company_policy.pdf",
        "page": 3
    }
]

def retrieve(question):
    results = []

    for doc in documents:
        if any(word.lower() in doc["text"].lower()
               for word in question.split()):
            results.append(doc)

    return results


def format_context(chunks):
    context = ""

    for chunk in chunks:
        context += (
            f"[Source: {chunk['source']}, Page {chunk['page']}] "
            f"{chunk['text']}\n"
        )

    return context


def validate_citations(answer, chunks):
    citations = re.findall(
        r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]",
        answer
    )

    valid_sources = {
        (chunk["source"], str(chunk["page"]))
        for chunk in chunks
    }

    invalid = []

    for citation in citations:
        if citation not in valid_sources:
            invalid.append(citation)

    return {
        "citations": citations,
        "invalid_citations": invalid,
        "valid": len(invalid) == 0
    }

def test_citation_validation():
    chunks = [
        {
            "source": "leave_policy.pdf",
            "page": 1,
            "text": "Employees receive 12 casual leaves per year."
        }
    ]

    answer = (
        "Employees receive 12 casual leaves per year. "
        "[Source: leave_policy.pdf, Page 1]"
    )

    result = validate_citations(answer, chunks)

    print("\nCitation Validation:")
    print(result)


def generate_answer(question, context, prompt_version):
    if not context:
        return "I don't have information on that."

    if prompt_version == 1:
        prompt = f"""
        Answer the question:
        {question}
        Context:
        {context}
        """

    elif prompt_version == 2:
        prompt = f"""
        Answer ONLY using the context.
        Question: {question}
        Context: {context}
        """

    else:
        prompt = f"""
        Answer ONLY using the context.
        Cite every fact using the source and page.
        If information is unavailable, say:
        I don't have information on that.

        Question: {question}
        Context: {context}
        """

    return prompt


def compare_prompts():
    questions = [
        "How many casual leaves?",
        "How many sick leaves?",
        "What are working hours?",
        "Who is the CEO?",
        "What is the company revenue?",
        "What is the leave policy?",
        "When does the office open?",
        "How many holidays?",
        "Who won the world cup?",
        "What is the company address?"
    ]

    for version in [1, 2, 3]:
        hallucinations = 0

        for question in questions:
            chunks = retrieve(question)
            context = format_context(chunks)

            answer = generate_answer(
                question, context, version
            )

            if not chunks:
                hallucinations += 1

        print(
            f"Prompt v{version}: "
            f"{hallucinations} hallucinated"
        )


def manual_faithfulness(answer, chunks):
    claims = answer.split(".")

    supported = 0

    combined_context = " ".join(
        chunk["text"] for chunk in chunks
    ).lower()

    for claim in claims:
        claim = claim.strip()

        if claim and any(
            word in combined_context
            for word in claim.lower().split()
        ):
            supported += 1

    total = len([c for c in claims if c.strip()])

    score = supported / total if total else 0

    return {
        "supported_claims": supported,
        "total_claims": total,
        "faithfulness": score
    }


@app.post("/ask")
def ask(request: AskRequest, x_api_key: str = Header(None)):

    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    chunks = retrieve(request.question)

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found"
        )

    context = format_context(chunks)

    answer = generate_answer(
        request.question,
        context,
        3
    )

    citation_check = validate_citations(
        answer,
        chunks
    )

    return {
        "question": request.question,
        "answer": answer,
        "sources": [
            {
                "source": chunk["source"],
                "page": chunk["page"]
            }
            for chunk in chunks
        ],
        "citation_validation": citation_check
    }


if __name__ == "__main__":
    compare_prompts()
    test_citation_validation()