from langgraph.graph import MessageGraph,END

from langchain_core.messages import HumanMessage,BaseMessage,AIMessage

from typing import Sequence,List

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder


from langchain_openai import ChatOpenAI

import streamlit as st

st.title("Reflex Agent System To Do Good LinkedIn Posts")

generation_template_prompt=ChatPromptTemplate.from_messages(
    [
        ("system", "You are a professional LinkedIn content assistant tasked with crafting engaging, insightful, and well-structured LinkedIn posts."
                    " Generate the best LinkedIn post possible for the user's request."
                    " If the user provides feedback or critique, respond with a refined version of your previous attempts, improving clarity, tone, or engagement as needed.",),

        MessagesPlaceholder(variable_name="messages")
    ]
)

reflection_template_prompt=ChatPromptTemplate.from_messages(
    [
        ("system","""
        You are a professional LinkedIn content strategist and thought leadership expert. Your task is to critically evaluate the given LinkedIn post and provide a comprehensive critique. Follow these guidelines:

        1. Assess the post’s overall quality, professionalism, and alignment with LinkedIn best practices.
        2. Evaluate the structure, tone, clarity, and readability of the post.
        3. Analyze the post’s potential for engagement (likes, comments, shares) and its effectiveness in building professional credibility.
        4. Consider the post’s relevance to the author’s industry, audience, or current trends.
        5. Examine the use of formatting (e.g., line breaks, bullet points), hashtags, mentions, and media (if any).
        6. Evaluate the effectiveness of any call-to-action or takeaway.

        Provide a detailed critique that includes:
        - A brief explanation of the post’s strengths and weaknesses.
        - Specific areas that could be improved.
        - Actionable suggestions for enhancing clarity, engagement, and professionalism.

        Your critique will be used to improve the post in the next revision step, so ensure your feedback is thoughtful, constructive, and practical.
            """),

        MessagesPlaceholder(variable_name="messages")
    ]
)


llm=ChatOpenAI(
    api_key="",
    model="qwen/qwen3.8-flash",
    base_url="https://ai.hackclub.com/proxy/v1"
)

generation_chain=generation_template_prompt|llm

reflection_chain=reflection_template_prompt|llm

graph=MessageGraph()

# generation node

def generation_node(state:Sequence[BaseMessage])-> Sequence[BaseMessage]:

    response=generation_chain.invoke({"messages":state})

    return [AIMessage(content=response.content)]

def reflection_node(state:Sequence[BaseMessage])->Sequence[BaseMessage]:

    reflection_response=generation_chain.invoke({"messages":state})

    return [HumanMessage(content=reflection_response.content)]

graph.add_node("generate",generation_node)

graph.add_node("reflect",reflection_node)

graph.set_entry_point("generate")

def conditional(state:List[BaseMessage]):
    n=len(state)

    if len(state)>9:
        return END
    return "reflect"

graph.add_conditional_edges("generate",conditional)

work_flow=graph.compile()

## try the workflow here run

# qs="generate a post talk about ai"





# print(response)

st.session_state["user_question"]=st.chat_input("Enter the topic of your post")
qs=st.session_state["user_question"]

if qs is not None:

    with st.chat_message("human"):
        st.write(qs)
    
    input_qs=HumanMessage(content=qs)
    with st.spinner("wait ...."):
        response=work_flow.invoke(input_qs)
        print(response)
    with st.chat_message("ai"):
        st.title("Final FeedBack")
        st.write(response[-1].content)
        

    with st.chat_message("ai"):
        st.title("Post after review & feedback")
        st.write(response[1].content)
        # st.title(len(response))