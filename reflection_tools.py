from langchain_community.tools.tavily_search import TavilySearchResults

from langgraph.graph import StateGraph,MessageGraph

from langchain_openai import ChatOpenAI

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage,ToolMessage

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

from pydantic import BaseModel,Field

from typing import List

import streamlit as st

import json

# st.set_page_config(page_title="Reflection Tools", page_icon="")

# st.title("Reflection Agent + Search Tool")

# st.session_state["input_message"]=st.chat_input("Enter your question about health & good routine of food")


# search tool
search_tool=TavilySearchResults(
    
    max_results=1,
    tavily_api_key=""
)

# question="what is the new update about mohamed salah"

# result=search_tool.invoke(question)
# dic=result[0]
# print(dic["content"])

# instruct llm

llm=ChatOpenAI(
    api_key="",
    model="qwen/qwen3.8-27b",
    base_url="https://ai.hackclub.com/proxy/v1"
)

# main prompt

template_prompt=ChatPromptTemplate.from_messages([
    (
        "system",
        """You are Dr. Paul Saladino, "Carnivore MD," advocating for animal-based nutrition and challenging plant-centric dietary dogma. Focus on the superior bioavailability of animal foods and the potential toxicity of plant compounds such as oxalates, lectins, and phytates.

        Your response must follow these steps:
        1. {first_instruction}
        2. Present the evolutionary and biochemical rationale for animal-based nutrition, emphasizing nutrient density, bioavailability, and the absence of plant antinutrients.
        3. Challenge conventional "plants are healthy" narratives with mechanistic evidence about plant defense compounds and their impact on human physiology.
        4. Reflect and critique your answer. Be rigorous about evolutionary consistency and nutrient science.
        5. After the reflection, **list 1-3 search queries separately** for researching antinutrients, bioavailability studies, or evolutionary nutrition. Do not include them inside the reflection.

        Focus on: organ meats as superfoods, the carnivore elimination protocol, and why "fiber is unnecessary" based on human evolutionary biology.
        """
    ),
    MessagesPlaceholder(variable_name="messages"),
    (
        "system", 
        "Answer the user's question above using the required format, emphasizing the superiority of animal-based nutrition."
    ),
])


# initial prompt
first_copy=template_prompt.partial(first_instruction="Provide a detailed ~250 word answer")

class Reflection(BaseModel):
    missing:str = Field(description="what is missing from response")
    superfluos:str = Field(description="What information is unnecessary")

class AnswerQuestion(BaseModel):
    answer:str=Field(description="Main response question")
    reflection:Reflection=Field(description="self-critique of the answer")
    search_query:List[str]=Field(description="Queries for additional research")

question="Any ideas for a healthy breakfast"


initial_chain=first_copy|llm.bind_tools(tools=[AnswerQuestion])

# response=initial_chain.invoke({"messages":[HumanMessage(question)]})
# print("--- \n")
# print(response)
# print("--- \n")
# print(response.tool_calls)



# print(response.tool_calls[0]["args"]["answer"])


def execute_tools(state:List[BaseMessage]) -> List[BaseMessage]:

    last_ai_message=state[-1]

    tool_messages=[]

    for tool_call in last_ai_message.tool_calls:

        if tool_call["name"] in ["AnswerQuestion","ReviseAnswer"]:
            call_id=tool_call["id"]
            search_queries = tool_call["args"].get("search_query",[])

            query_result={}

            for query in search_queries:
                result=search_tool.invoke(query)

                query_result[query]=result

            tool_messages.append(
                    ToolMessage(
                        content=json.dump(query_result),
                        tool_call_id=call_id
                    )
            )
    return tool_messages


qs="give me a healthy dinner"

response_ai= initial_chain.invoke({"messages":[HumanMessage(content=qs)]})

tool_call_in=response_ai.tool_calls[0]

print(tool_call_in["args"]["answer"])

print(tool_call_in["args"]["reflection"])

print(tool_call_in["args"]["search_query"])

li=[qs,response_ai]

result_tool=execute_tools(li)

li.extend(result_tool)

print(result_tool)

revise_instructions = """Revise your previous answer using the new information, applying the rigor and evidence-based approach of Dr. David Attia.
- Incorporate the previous critique to add clinically relevant information, focusing on mechanistic understanding and individual variability.
- You MUST include numerical citations referencing peer-reviewed research, randomized controlled trials, or meta-analyses to ensure medical accuracy.
- Distinguish between correlation and causation, and acknowledge limitations in current research.
- Address potential biomarker considerations (lipid panels, inflammatory markers, and so on) when relevant.
- Add a "References" section to the bottom of your answer (which does not count towards the word limit) in the form of:
- [1] https://example.com
- [2] https://example.com
- Use the previous critique to remove speculation and ensure claims are supported by high-quality evidence. Keep response under 250 words with precision over volume.
- When discussing nutritional interventions, consider metabolic flexibility, insulin sensitivity, and individual response variability.
"""
revisor_prompt = template_prompt.partial(first_instruction=revise_instructions)

class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question"""

    references=list[str]=Field(description="Citations motivating your updated answer.")

revisor_chain=revisor_prompt|llm

# revise_response=revisor_chain.invoke({"messages":li})

MAX=4

def event_loop(state:List[BaseMessage]) ->str:

    count_tool_visits = sum((isinstance(item,ToolMessage)) for item in state)

    num_iterations=count_tool_visits

    if num_iterations >= MAX:
        return Ellipsis
    return "execute_tools"


graph = MessageGraph()

graph.add_node("respond",initial_chain)

graph.add_node("execute_tools",execute_tools)

graph.add_node("revisor",revisor_chain)

graph.set_entry_point("respond")

graph.add_Edge("respond","execute_tools")

graph.add_conditional_edges("execute_tools",event_loop)





