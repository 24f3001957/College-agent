from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama 
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

# 1. We move the raw configuration parameters into a clean generator function
def initialize_agent_system():
    llm = ChatOllama(
        model="qwen3.5:4b", # or qwen2.5:3b
        temperature=0,
        keep_alive=-1,
        num_ctx=2048,      # Keeps memory foot print tightly optimized
        num_predict=256    # Fast, snappy token generation caps
    )
    
    tools = [
        calculate_attendance,
        calculate_result,
        calculate_fee_balance,
        calculate_library_fine,
        calculate_hostel_fee,
        get_student_information
    ]
    
    prompt = ChatPromptTemplate.from_messages([
        (
            "system", 
            "You are a precise Student Assistant. Use the available tools whenever required. "
            "Strictly follow these formatting rules:\n"
            "1. Only apply the currency symbol (₹) to outputs coming from fee, fine, or hostel calculators.\n"
            "2. Do NOT add currency symbols or '₹' to marks, averages, grades, or attendance percentages.\n"
            "3. Keep your final answers clear, concise, and professional."
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])
    
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


@tool
def calculate_attendance(total_classes: int, attended_classes: int) -> dict:
    """Calculates attendance percentage and exam eligibility status."""
    if total_classes <= 0:
        return {"error": "Total classes must be greater than zero."}
    percentage = (attended_classes / total_classes) * 100
    eligible = percentage >= 75
    return {
        "attendance_percentage": f"{percentage:.2f}%",
        "exam_eligibility_status": "Eligible for Exam" if eligible else "Not Eligible for Exam"
    }

@tool
def calculate_result(marks: list[float]) -> dict:
    """Calculates average marks, grade, and pass/fail status for 5 subjects."""
    if len(marks) != 5:
        return {"error": "Please provide marks for exactly 5 subjects."}
    average = sum(marks) / len(marks)
    
    if average >= 90: grade = "A"
    elif average >= 75: grade = "B"
    elif average >= 60: grade = "C"
    else: grade = "D"
        
    status = "Pass" if average >= 50 else "Fail"
    return {"average_marks": round(average, 2), "grade": grade, "status": status}

@tool
def calculate_fee_balance(total_course_fee: float, amount_paid: float) -> dict:
    """Calculates the pending course fee amount."""
    return {"pending_fee_amount": f"₹{total_course_fee - amount_paid:.2f}"}

@tool
def calculate_library_fine(delayed_days: int) -> dict:
    """Calculates library fine based on the number of delayed days."""
    return {"fine_amount": f"₹{5 * delayed_days:.2f}"}

@tool
def calculate_hostel_fee(monthly_hostel_fee: float, months_stayed: int) -> dict:
    """Calculates total hostel fee based on monthly rent and duration of stay."""
    return {"total_hostel_fee": f"₹{monthly_hostel_fee * months_stayed:.2f}"}

@tool
def get_student_information(student_id: str) -> dict:
    """Retrieves student details from the database using their Student ID."""
    student_db = {
        "24bce7880": {"name": "Arjun Sharma", "department": "Data Science", "year": "2nd Year"},
        "24bce7654": {"name": "Sneha Reddy", "department": "Computer Science", "year": "3rd Year"}
    }
    return student_db.get(student_id, {"error": "Student ID not found."})


# This ensures terminal execution still works perfectly for your assignment
if __name__ == "__main__":
    print("\nTerminal Mode Initializing...")
    agent_executor = initialize_agent_system()
    while True:
        user_query = input("You: ")
        
        if user_query.strip().lower() in ['exit', 'quit', 'end']:
            print("Exiting College Assistant. Goodbye!")
            break
            
        if not user_query.strip():
            continue
            
        try:
            response = agent_executor.invoke({"input": user_query})
            
            print("\nAssistant:")
            print(response["output"])
            print("-" * 50 + "\n")
            
        except Exception as e:
            print(f"\nAn error occurred while running the agent: {e}\n")