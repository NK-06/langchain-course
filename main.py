from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
# from langchain_openapi import ChatOpenAI
from langchain_core.tools import tool
import langchain_ollama
from requests import Response
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from tavily import TavilyClient
# import os
from langchain_tavily import TavilySearch

from typing import List     # for data parsing and serialization
from pydantic import BaseModel, Field   # allow to add metadata to our models attributes

from langchain.chat_models import initi_chat_model
from langchain.tools import Tool

load_dotenv()


#Task 2.3 : using structued response
class Source(BaseModel):
    """ Schema for the source used by the agent"""
    url: str = Field(description="The url of the source")

class AgentResponse(BaseModel):
    """ Schema for the agent response with sources and answer"""
    answer: str = Field(description="The answer to the question")
    sources: List[Source] = Field(default_factory= list, description="List of sources used by the agent")


# Task 2.1 : using tavily search tool to search over the internet by using travily directly
'''
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def search(query: str) -> str:
    """
    Tool that searches over the internet
    Args:
        query: The query to search for
    Returns:
        The search results.
    """
    print(f"Searching for : {query}")
    return tavily.search(query=query) # web search will happen here

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite") 
tools = [search]
agent = create_agent(model = llm, tools=tools)
'''

# Task 2.2 : using tavily search tool to search over the internet by using langchain travily

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite") 
tools = [TavilySearch()]    # no need to use @tool as TavilySearch already has it's own tool decorator
# agent = create_agent(model = llm, tools=tools)     # Task 2.2
agent = create_agent(model = llm, tools=tools, response_format=AgentResponse) # Task 2.3


def main():
    print("Hello from langchain-course!")
    # For Task 2
    response = agent.invoke({"messages": HumanMessage(content="search for 3 job postings for an ai engineer using langchain in the Delhi NCR on linkedin and list their details?")})
    print(response)


# Task 1 :  just basic code to connect and use LLM(ollama or gemini) in Langchain
'''
    information = """
    Elon Reeve Musk born June 28, 1971) is an industrialist. He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $858.9 billion.

Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there. He received bachelor's degrees in 1997 from the University of Pennsylvania before moving to California, United States, to pursue business ventures. In 1995, he co-founded Zip2, a web software company. Following its sale in 1999, he co-founded X.com, an e-commerce payment system that merged with Confinity in March 2000 to form PayPal.

Musk was the largest donor in the 2024 United States presidential election, in which he supported Republican nominee Donald Trump. After Trump's inauguration in January 2025, Musk served as a Senior Advisor to President Trump and the de facto head of the Department of Government Efficiency (DOGE). Musk left the Trump administration in May 2025 and returned to managing his companies; shortly thereafter he had a public feud with Trump. Musk also became the largest political donor in American history when he supported Republican nominees in the 2026 midterm elections.
"""
    
    summary_template = """
    Summarize the following information {information}, I want to create
    1. A short summary
    2. two interesting facts about the subject
    provide response in proper format json manner and no redundant information should be there.
    response should be in points format.
    """
    summary_prompt_template = PromptTemplate(
        input_variables=["information"],template=summary_template
    )

    # llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite") 
    llm = ChatOllama(model="gemma3:270m") # gtp-oss
    chain = summary_prompt_template | llm
    response = chain.invoke(input = {"information": information})
    print(response.content)
    '''

if __name__ == "__main__":
    main()

