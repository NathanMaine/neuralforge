"""The baseline: the least a chat with documents can be.

Embed the question, take the nearest passages, make one model call. No keyword
ranking, no preference for current documents, no layers, no graph, no rails. The
difference from the platform's chat is what all of those add.

It talks to the servers named in the environment, as the API does, so run it
where the API runs.
"""
import asyncio

from forge.core import embeddings, nim_client, qdrant_client

_PROMPT = "Answer the question using only the context.\n\nContext:\n{context}\n\nQuestion: {question}"


async def answer(question: str, passages: int) -> dict:
    vector = await embeddings.get_embedding(question)
    if vector is None:
        raise RuntimeError("the embedding service gave no answer")
    hits = qdrant_client.search_vectors(vector, limit=passages)
    if not hits:  # this would measure the model without documents, under the wrong name
        raise RuntimeError("the collection gave no passages")
    context = "\n\n".join(f"{hit['title']}\n{hit['text']}" for hit in hits)
    reply = await nim_client.chat_completion(
        [{"role": "user", "content": _PROMPT.format(context=context, question=question)}],
        max_tokens=1000, temperature=0,
    )
    if reply is None:
        raise RuntimeError("the model gave no answer")
    content = reply["choices"][0]["message"].get("content")
    if not content:
        raise RuntimeError("the model returned an empty answer")
    return {
        "answer": content,
        "model": reply.get("model"),
        "usage": reply.get("usage"),
        "passages": [{key: value for key, value in hit.items() if key != "text"} for hit in hits],
    }


def caller(passages: int):
    """A chat function for :func:`forge.eval.golden.run`."""
    loop = asyncio.new_event_loop()  # the embedding client stays tied to one loop
    return lambda question: loop.run_until_complete(answer(question, passages))
