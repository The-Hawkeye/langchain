from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "deepseek-ai/DeepSeek-R1",task = "text-generation")

model = ChatHuggingFace(llm = llm)

# 1 prompt is to get detailed report
# 2 prompt to get summary

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=['topic']
)

template2 = PromptTemplate(
    template="Write a 5 line report on following text . /n {text}",
    input_variables=['text']
)

prompt1= template1.invoke({'topic': 'black hole'})
result = model.invoke(prompt1)
prompt2= template2.invoke({'text': result.content})
response = model.invoke(prompt2)

parser = StrOutputParser()
# Chain in langchain , basically a pipeline
chain = template1 | model | parser | template2 | model | parser

response = chain.invoke({'topic': 'black hole'})
print(response)