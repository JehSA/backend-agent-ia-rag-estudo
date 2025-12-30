from langchain_chroma.vectorstores import Chroma
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv


load_dotenv()

CAMINHO_db = "db"

prompt_template = """
    Responda a pergunta do usuário:
    {pergunta}

    com base nessas informações abaixo:
    {base_conhecimento}

    Se  você não encontar a resposta para a pergunta do usuário nessas informações,
    responda "Desculpe, não sei a resposta para essa pergunta."
"""

def perguntar():
    pergunta = input("Digite sua pergunta: ")

    # Carregar o banco de dados de conhecimento
    funcao_embedding = OpenAIEmbeddings()
    db = Chroma(persist_directory=CAMINHO_db, embedding_function=funcao_embedding)

    # Comparar a pergunta do usuário (embendding) com o meu banco de dados
    resultados = db.similarity_search_with_relevance_scores(pergunta, k=4)

    #print(resultados)
    #print(len(resultados))

    if len(resultados) == 0 or resultados[0][1] < 0.7:
        print("Desculpe, não sei a resposta para essa pergunta.")
        return

    textos_resultados = []

    for resultado in resultados:
        texto = resultado[0].page_content
        textos_resultados.append(texto)

    base_conhecimento = "\n\n----\n\n".join(textos_resultados)

    prompt = ChatPromptTemplate.from_template(prompt_template)

    prompt = prompt.invoke({"pergunta": pergunta, "base_conhecimento": base_conhecimento})
    #print(prompt)

    modelo = ChatOpenAI()
    texto_resposta = modelo.invoke(prompt).content
    print("Resposta da IA:", texto_resposta)


perguntar()