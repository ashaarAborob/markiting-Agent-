import os
import json
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama

# ----------------------------
# LLM
# ----------------------------
llm = ChatOllama(model="qwen3:0.6b")

# ----------------------------
# STATE
# ----------------------------
class MarketingState(TypedDict, total=False):
    user_request: str
    project_match: str
    policy: str
    requirement: str
    strategy: str
    content: str
    validated: bool
    feedback_reason: str
    final_output: str

# ----------------------------
# GET POLICY (LLM-based)
# ----------------------------
def get_policy(state: MarketingState) -> MarketingState:
    project = state.get('user_request')
    if not project:
        project = input("Describe your project or product: ").strip()
        state['user_request'] = project

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(BASE_DIR, "DB.json")

    with open(db_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    projects_list = "\n".join([f"- {name}" for name in data.keys()])

    prompt = f"""
You are a project similarity expert.

User described their project as:
"{project}"

We have the following projects in our database:
{projects_list}

Question:
1. Which project is the most similar to the user's project? Return only the project name.
2. Provide a similarity score between 0 (not similar) and 1 (very similar).

Return in JSON format like:
{{"best_match": "Project Name", "score": 0.85}}
"""
    response = llm.invoke(prompt).content

    try:
        result = json.loads(response)
        best_match = result.get("best_match")
        score = result.get("score", 0)
    except Exception:
        best_match = None
        score = 0

    if best_match and score > 0.3 and best_match in data:
        entry = data[best_match]
        state['project_match'] = best_match
        topics = entry.get("topics", [])
        mandatory = entry.get("mandatory_elements", [])
        policy_prompt = f"""
You are a project policy expert.

User described their project as:
{project}

The most similar project in our DB is "{best_match}" with:
Topics: {topics}
Mandatory elements: {mandatory}

Generate a clear and concise project policy for the user that can guide content creation.
"""
    else:
        state['project_match'] = None
        policy_prompt = f"""
You are a project policy expert.

User described their project as:
{project}

Generate a clear and concise project policy that can guide content creation.
"""
    policy_response = llm.invoke(policy_prompt).content
    state['policy'] = policy_response
    return state

# ----------------------------
# WRITE REQUIREMENT
# ----------------------------
def write_requirement(state: MarketingState, user_post_idea: str = None) -> MarketingState:
    if not user_post_idea:
        user_post_idea = input("Describe what you want to post: ").strip()

    policy = state.get('policy', '')

    prompt = f"""
You are a content strategist.

User wants to post:
{user_post_idea}

Project policy:
{policy}

Generate a structured content requirement including:
- Main Idea
- Content Type
- Target Audience
- Objectives
- Mandatory Elements
- Constraints
"""
    response = llm.invoke(prompt).content
    state['requirement'] = response
    return state

# ----------------------------
# PRE-GENERATE STRATEGY
# ----------------------------
def preGenerate_strategy(state: MarketingState) -> MarketingState:
    brief = state['requirement']
    policy = state['policy']

    prompt = f"""
You are a content planning expert.

Using the following:

Requirement:
{brief}

Policy:
{policy}

Generate a clear pre-generation strategy to create content that follows all rules and meets objectives.
"""
    strategy = llm.invoke(prompt).content
    state['strategy'] = strategy
    return state

# ----------------------------
# WRITE CONTENT (مع مراعاة feedback)
# ----------------------------
def write_content(state: MarketingState) -> MarketingState:
    strategy = state['strategy']
    feedback = state.get('feedback_reason', '')

    prompt = f"""
Generate ONLY a short social media post based on this strategy:
{strategy}

User feedback on previous content (if any):
{feedback}

Include:
- Text ready to post
- Relevant hashtags

Do NOT include analysis, content types, or focus areas.
"""
    content = llm.invoke(prompt).content
    state['final_output'] = content
    state['content'] = content
    return state

# ----------------------------
# USER FEEDBACK
# ----------------------------
def user_feedback(state: MarketingState) -> MarketingState:
    feedback = input("\nDo you like the generated content? (yes/no) > ").strip().lower()
    if feedback == 'yes':
        state['validated'] = True
        print("\nContent approved!")
    else:
        state['validated'] = False
        reason = input("Why didn't you like it? > ").strip()
        state['feedback_reason'] = reason
        print("\nRegenerating content based on feedback without asking for project again...")

        # Regenerate content using the same project and feedback
        write_requirement(state, user_post_idea=state['user_request'])
        preGenerate_strategy(state)
        write_content(state)
        # Ask feedback again recursively
        user_feedback(state)
    return state

# ----------------------------
# BUILD LANGGRAPH
# ----------------------------
def build_graph():
    workflow = StateGraph(MarketingState)

    workflow.add_node("policy", get_policy)
    workflow.add_node("requirement", write_requirement)
    workflow.add_node("strategy", preGenerate_strategy)
    workflow.add_node("content", write_content)
    workflow.add_node("feedback", user_feedback)

    workflow.add_edge("policy", "requirement")
    workflow.add_edge("requirement", "strategy")
    workflow.add_edge("strategy", "content")
    workflow.add_edge("content", "feedback")
    workflow.add_edge("feedback", END)

    compiled_workflow = workflow.compile()
    png_bytes = compiled_workflow.get_graph().draw_mermaid_png()
    with open("workflow_graph.png", "wb") as f:
        f.write(png_bytes)
    return compiled_workflow

# ----------------------------
# RUN AGENT
# ----------------------------
def run_agent():
    print("=== Marketing Agent Started ===")

    state: MarketingState = {
        "user_request": "",
        "project_match": "",
        "policy": None,
        "requirement": None,
        "strategy": None,
        "content": None,
        "validated": None,
        "feedback_reason": None,
        "final_output": None
    }

    # Step 1 — Get Policy
    get_policy(state)
    print("\n=== Project Policy ===\n")
    print(state["policy"])

    # Step 2 — Write Requirement
    write_requirement(state)
    print("\n=== Content Requirement ===\n")
    print(state["requirement"])

    # Step 3 — Pre-generate Strategy
    preGenerate_strategy(state)
    print("\n=== Pre-generation Strategy ===\n")
    print(state["strategy"])

    # Step 4 — Write Content
    write_content(state)
    print("\n=== Generated Content ===\n")
    print(state["content"])

    # Step 5 — User Feedback
    user_feedback(state)

    print("\n=== Agent Finished ===")

# ----------------------------
# MAIN ENTRY
# ----------------------------
if __name__ == "__main__":
    run_agent()
