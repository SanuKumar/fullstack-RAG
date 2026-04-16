from operator import itemgetter
from dotenv import load_dotenv

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

from src.qdrant import get_vector_store  # import from your qdrant.py

load_dotenv()

vector_store = get_vector_store()  # now defined

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.2,
)

model = ChatHuggingFace(llm=llm)

prompt_template = """
Answer the question based on the following context, in a concise manner. If you don't know the answer, say you don't know.

Context:
{context}
Question:
{question}
Answer:
"""

prompt = ChatPromptTemplate.from_template(prompt_template)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def create_chain():
    chain = (
        {
            "context": retriever,          # raw docs, no format_docs here
            "question": RunnablePassthrough(),
        }
        | RunnableParallel({
            "response": (
                {
                    "context": lambda x: format_docs(x["context"]),
                    "question": itemgetter("question"),
                }
                | prompt
                | model
            ),
            "context": itemgetter("context")  # returns raw Document list
        })
    )
    return chain


def get_answers_and_docs(question: str):
    chain = create_chain()
    response = chain.invoke(question)
    return {
        "answer": response["response"].content,
        "context": response["context"]
    }


response = get_answers_and_docs("Who is the author of the article?")
print("Answer:", response["answer"])
