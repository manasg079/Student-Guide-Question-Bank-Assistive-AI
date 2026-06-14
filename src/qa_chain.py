from langchain_community.chat_models import ChatOllama

def get_answer(vectorstore, query):

    docs = vectorstore.similarity_search(query)

    context = "\n".join([doc.page_content for doc in docs])

    llm = ChatOllama(model="llama3")

    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question: {query}
"""

    response = llm.invoke(prompt)

    return response.content