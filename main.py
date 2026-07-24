from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough

model = ChatMistralAI(model_name="mistral-small-2506")

parser = StrOutputParser()

detect_prompt = ChatPromptTemplate.from_messages([
     (
        "system",
        """You are a language detection tool.
Your ONLY job is to identify the language of the given text.
Rules:
- Reply with ONLY the language name. Example: Hindi, Gujarati, French, Spanish
- Do NOT translate
- Do NOT explain
- Do NOT add punctuation or extra words
- Just one word: the language name"""
    ),
    ("human" , "{text}")
])

translation_prompt = ChatPromptTemplate.from_messages([
  (
        "system",
        """You are a translation tool.
Your ONLY job is to translate the given text to English.
Rules:
- Reply with ONLY the translated English text
- Do NOT explain the translation
- Do NOT add notes or comments
- Do NOT say "Here is the translation" or anything like that
- Just return the raw translated text and nothing else"""
    ),
    ("human", "{text}")
])

detect_chain = detect_prompt | model | parser
translate_chain = translation_prompt | model | parser

chain = RunnableParallel({
    "language":detect_chain,
    "translated":translate_chain,
})

while True:
    query = input("You: ")
    if query == "0":
        break
    result = chain.invoke({"text": query})
    # print(result)

    print("Language: ==========================================\n", result["language"])
    print("==========================================")
    print("Translator: ==========================================\n", result["translated"])