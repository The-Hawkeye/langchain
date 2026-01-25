# Create Chat Template 
# load chat history
# create prompt

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage


chat_prompt = ChatPromptTemplate(
    [
        ('system', 'You are a helpful customer support agent'),
        MessagesPlaceholder(variable_name='chat_history'),
        ('human', '{query}')
    ]
)

chat_history = []

with open('chat_history.txt') as file:
    chat_history.extend(file.readline())


print(chat_history)

chat_prompt.invoke(
    {'chat_history': chat_history, 'query':"Where is my refund"}
)