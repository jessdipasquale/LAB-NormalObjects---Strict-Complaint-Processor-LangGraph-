import os
from dotenv import load_dotenv
from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from datetime import datetime

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY")
)

#State definition TypedDict
class ComplaintState(TypedDict):
    complaint: str                    # Original complaint text
    category: str                     # portal | monster | psychic | environmental | other
    is_valid: bool                    # Did the complaint pass validation?
    validation_reason: str            # Why valid or invalid
    investigation_results: str        # Findings from investigation
    resolution: str                   # Proposed resolution
    effectiveness_rating: str         # high | medium | low
    closure_confirmed: bool           # Was the complaint properly closed?
    workflow_path: List[str]          # Tracks every step visited
    status: str                       # Current workflow status
    timestamp: str                    # Final closure timestamp
    rejection_reason: Optional[str]   # Reason for rejection if invalid

#Step2
def intake_node(state: ComplaintState) -> ComplaintState:
    """Step 1: Parse and categorize the complaint"""
    print("\n[INTAKE] Processing complaint...")
    
    complaint = state["complaint"]
    
    # Ask the LLM to categorize the complaint into one of five categories
    categorization_prompt = f"""Categorize this Downside Up complaint into EXACTLY one category:
- portal: Issues with portal timing, location, or behavior
- monster: Issues with creature behavior (demogorgons, etc.)
- psychic: Issues with psychic abilities or limitations
- environmental: Issues with electricity, weather, or physical environment
- other: Anything else

Complaint: {complaint}

Respond with ONLY the category name (portal, monster, psychic, environmental, or other)."""

    response = llm.invoke([HumanMessage(content=categorization_prompt)])
    category = response.content.strip().lower()
    
    # Safety check: if LLM returns something unexpected, fallback to "other"
    valid_categories = ["portal", "monster", "psychic", "environmental", "other"]
    if category not in valid_categories:
        category = "other"
    
    print(f"[INTAKE] Categorized as: {category}")
    
    # Return updated state
    return {
        **state,
        "category": category,
        "workflow_path": state.get("workflow_path", []) + ["intake"],
        "status": "intake_complete"
    }

def validate_node(state: ComplaintState) -> ComplaintState:
    """Step 2: Validate the complaint against Bloyce's Protocol rules"""
    print("\n[VALIDATE] Validating complaint...")
    
    complaint = state["complaint"]
    category = state["category"]
    
    # "other" category is automatically escalated for manual review
    if category == "other":
        print("[VALIDATE] Category 'other' → auto-escalated for manual review")
        return {
            **state,
            "is_valid": False,
            "validation_reason": "Category 'other' requires manual review and escalation.",
            "rejection_reason": "Auto-escalated: category 'other' requires human review.",
            "workflow_path": state["workflow_path"] + ["validate"],
            "status": "rejected"
        }
    
    # Validation rules per category, as defined in Bloyce's Protocol
    rules = {
        "portal": "Must reference specific location or timing anomalies",
        "monster": "Must describe creature behavior or interactions",
        "psychic": "Must reference specific ability limitations or malfunctions",
        "environmental": "Must connect to electricity, weather, or observable physical phenomena"
    }
    
    # Ask the LLM to validate against the specific rule
    prompt = f"""You are a complaint validator for the Downside Up Complaint Bureau.

Category: {category}
Validation rule: {rules[category]}
Complaint: {complaint}

Does this complaint satisfy the validation rule?
Also check if it contains essential details (who/what/when/where).

Respond in this exact format:
VALID: true or false
REASON: brief explanation"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content.strip()
    
    # Parse the LLM response
    is_valid = "true" in result.lower().split("valid:")[1].split("\n")[0].lower()
    reason = result.split("REASON:")[1].strip() if "REASON:" in result else "No reason provided"
    
    print(f"[VALIDATE] Valid: {is_valid} | Reason: {reason}")
    
    return {
        **state,
        "is_valid": is_valid,
        "validation_reason": reason,
        "rejection_reason": reason if not is_valid else None,
        "workflow_path": state["workflow_path"] + ["validate"],
        "status": "valid" if is_valid else "rejected"
    }

def investigation_node(state: ComplaintState) -> ComplaintState:
    """Step 3: Investigate the complaint based on its category"""
    print("\n[INVESTIGATE] Gathering evidence...")
    
    complaint = state["complaint"]
    category = state["category"]
    
    # Investigation focus areas per category, as defined in Bloyce's Protocol
    investigation_focus = {
        "portal": "temporal patterns, location consistency, and environmental factors",
        "monster": "behavioral data, interaction patterns, and environmental triggers",
        "psychic": "ability specifications, tested limitations, and contextual factors",
        "environmental": "power line activity, atmospheric conditions, and anomaly correlation"
    }
    
    prompt = f"""You are an investigator for the Downside Up Complaint Bureau.

Complaint: {complaint}
Category: {category}
Investigation focus: {investigation_focus.get(category, "general investigation")}

Conduct a thorough investigation. Document:
1. Key findings
2. Evidence gathered
3. Patterns identified
4. Risk assessment

Provide a structured investigation report."""

    response = llm.invoke([HumanMessage(content=prompt)])
    
    print(f"[INVESTIGATE] Investigation complete.")
    
    return {
        **state,
        "investigation_results": response.content.strip(),
        "workflow_path": state["workflow_path"] + ["investigate"],
        "status": "investigated"
    }

def resolution_node(state: ComplaintState) -> ComplaintState:
    """Step 4: Generate a resolution based on investigation results"""
    print("\n[RESOLVE] Generating resolution...")
    
    complaint = state["complaint"]
    category = state["category"]
    investigation = state["investigation_results"]
    
    prompt = f"""You are a resolution specialist for the Downside Up Complaint Bureau.

Original Complaint: {complaint}
Category: {category}
Investigation Results: {investigation}

Based on Bloyce's Protocol, provide:
1. RESOLUTION: A specific resolution referencing established Downside Up procedures
2. EFFECTIVENESS: Rate the resolution (high/medium/low) with justification
3. ESCALATION: State if escalation to specialized team is needed (yes/no)

Note: Environmental and monster complaints may require escalation.

Format your response as:
RESOLUTION: [your resolution]
EFFECTIVENESS: [high/medium/low] - [justification]
ESCALATION: [yes/no] - [reason]"""

    response = llm.invoke([HumanMessage(content=prompt)])
    result = response.content.strip()
    
    # Extract effectiveness rating from response
    effectiveness = "medium"  # default fallback
    if "EFFECTIVENESS:" in result:
        eff_line = result.split("EFFECTIVENESS:")[1].split("\n")[0].lower()
        if "high" in eff_line:
            effectiveness = "high"
        elif "low" in eff_line:
            effectiveness = "low"
    
    print(f"[RESOLVE] Resolution generated. Effectiveness: {effectiveness}")
    
    return {
        **state,
        "resolution": result,
        "effectiveness_rating": effectiveness,
        "workflow_path": state["workflow_path"] + ["resolve"],
        "status": "resolved"
    }

def closure_node(state: ComplaintState) -> ComplaintState:
    """Step 5: Close the complaint and log the final outcome"""
    print("\n[CLOSE] Closing complaint...")
    
    effectiveness = state["effectiveness_rating"]
    
    # Low effectiveness requires a 30-day follow-up checkpoint per Bloyce's Protocol
    follow_up_note = ""
    if effectiveness == "low":
        follow_up_note = "⚠️ LOW EFFECTIVENESS: 30-day follow-up checkpoint required."
    
    timestamp = datetime.now().isoformat()
    
    # Final closure log as required by Bloyce's Protocol
    closure_summary = f"""
=== COMPLAINT CLOSED ===
Category: {state['category']}
Resolution: Applied
Effectiveness: {effectiveness}
Outcome: Resolved via Bloyce's Protocol
Timestamp: {timestamp}
Workflow Path: {' → '.join(state['workflow_path'] + ['close'])}
{follow_up_note}
"""
    print(closure_summary)
    
    return {
        **state,
        "closure_confirmed": True,
        "timestamp": timestamp,
        "workflow_path": state["workflow_path"] + ["close"],
        "status": "closed"
    }

def rejection_node(state: ComplaintState) -> ComplaintState:
    """Handle rejected or escalated complaints"""
    print("\n[REJECT] Complaint rejected or escalated.")
    
    reason = state.get("rejection_reason", "Insufficient details provided")
    
    print(f"[REJECT] Reason: {reason}")
    print("[REJECT] Please resubmit with more details.")
    
    return {
        **state,
        "closure_confirmed": False,
        "timestamp": datetime.now().isoformat(),
        "workflow_path": state["workflow_path"] + ["reject"],
        "status": "rejected_final"
    }

#Step3 
def route_after_validation(state: ComplaintState) -> str:
    """Conditional routing after validation:
    - Valid complaint → investigate
    - Invalid complaint → reject
    """
    if state["is_valid"]:
        return "investigate"
    else:
        return "reject"


# ===== BUILD THE GRAPH =====
workflow = StateGraph(ComplaintState)

# Add all nodes to the graph
workflow.add_node("intake", intake_node)
workflow.add_node("validate", validate_node)
workflow.add_node("investigate", investigation_node)
workflow.add_node("resolve", resolution_node)
workflow.add_node("close", closure_node)
workflow.add_node("reject", rejection_node)

# Set the entry point
workflow.set_entry_point("intake")

# Linear edge: intake always goes to validate
workflow.add_edge("intake", "validate")

# Conditional edge after validate: valid → investigate, invalid → reject
workflow.add_conditional_edges(
    "validate",
    route_after_validation,
    {
        "investigate": "investigate",
        "reject": "reject"
    }
)

# Linear happy path: investigate → resolve → close
workflow.add_edge("investigate", "resolve")
workflow.add_edge("resolve", "close")

# Both endings lead to END
workflow.add_edge("close", END)
workflow.add_edge("reject", END)

# Compile the graph
app = workflow.compile()

def save_graph_image(filename: str = "workflow_graph.png"):
    """Save the workflow graph as a PNG image"""
    graph_image = app.get_graph().draw_png()
    with open(filename, "wb") as f:
        f.write(graph_image)
    print(f"Graph saved as {filename}")


# Save the graph
save_graph_image()

#Step4
def process_complaint(complaint_text: str) -> ComplaintState:
    """Process a single complaint through the entire workflow"""
    
    print("\n" + "="*60)
    print(f"COMPLAINT: {complaint_text}")
    print("="*60)
    
    # Define the initial state for each complaint
    initial_state: ComplaintState = {
        "complaint": complaint_text,
        "category": "",
        "is_valid": False,
        "validation_reason": "",
        "investigation_results": "",
        "resolution": "",
        "effectiveness_rating": "",
        "closure_confirmed": False,
        "workflow_path": [],
        "status": "new",
        "timestamp": "",
        "rejection_reason": None
    }
    
    # Run the workflow
    final_state = app.invoke(initial_state)
    return final_state

#Step5
def visualize_workflow_path(state: ComplaintState):
    """Print the workflow path taken by the complaint"""
    path = state["workflow_path"]
    print("\nWORKFLOW PATH:")
    print(" → ".join([f"[{step.upper()}]" for step in path]))
    print(f"Final status: {state['status']}")


# run tests
if __name__ == "__main__":

    test_complaints = [
        # Valid complaints
        "The Downside Up portal opens at different times each day near Hawkins Lab. How do I predict when it will appear at this location?",
        "Demogorgons sometimes work together and sometimes fight each other near the quarry. What determines their behavior?",
        "El can move small objects with her mind but completely fails to lift rocks heavier than 5kg. Why is there this limitation?",
        "The power lines near Maple Street flicker violently during every storm, and strange creatures appear right after. What is the connection?",
        # Invalid complaint
        "This is not a valid complaint about something completely random and unrelated"
    ]
    
    results = []
    
    # Process each complaint and collect results
    for complaint in test_complaints:
        result = process_complaint(complaint)
        visualize_workflow_path(result)
        results.append(result)
        print("\n" + "-"*60)
    
    # Print final summary
    print("\n\nPROCESSING SUMMARY")
    print("="*60)
    for i, (complaint, result) in enumerate(zip(test_complaints, results)):
        status_emoji = "✅" if result["status"] == "closed" else "❌"
        print(f"{status_emoji} Complaint {i+1}: [{result['category'].upper()}] → {result['status']}")

#Step5