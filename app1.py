import os
import traceback
from typing import TypedDict, Dict, Any, List
import pypdf
import chainlit as cl
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

# Force secure path handling for VSCode Environment loading
from pathlib import Path
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

# --- GLOBAL LLM DEFINITION ---
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if OPENAI_API_KEY:
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.0, api_key=OPENAI_API_KEY)
else:
    llm = None


# --- 1. PYDANTIC SCHEMAS ---
class RequirementMatch(BaseModel):
    matching_percentage: int = Field(description="Overall matching percentage factor (0 to 100) between the resume and the job requirements.")
    justification: str = Field(description="A concise summary justifying why this matching factor percentage was assigned.")
    key_strengths: List[str] = Field(description="Top criteria from the job requirements that the candidate strongly satisfies.")
    key_deficiencies: List[str] = Field(description="Top critical gaps or missing requirements keeping the percentage lower.")

class SkillsAnalysis(BaseModel):
    matched_skills: List[str] = Field(description="List of skills present in both the resume and the job description.")
    missing_skills: List[str] = Field(description="List of required or preferred skills missing from the resume.")

class GapsAnalysis(BaseModel):
    skill_gaps: List[str] = Field(description="Technical or soft skill gaps identified.")
    experience_gaps: List[str] = Field(description="Gaps in leadership, industry exposure, or timeline.")

class RecommendationsList(BaseModel):
    resume_edits: List[str] = Field(description="Actionable formatting or bullet point rewrites.")
    upskilling_suggestions: List[str] = Field(description="Courses, certifications, or projects to bridge gaps.")


# --- 2. GRAPH STATE DEFINITION ---
class EvaluationState(TypedDict):
    resume_text: str
    job_description: str
    match_factor: Dict[str, Any]
    skills: Dict[str, Any]
    gaps: Dict[str, Any]
    recommendations: Dict[str, Any]
    final_report: str


# --- 3. GRAPH NODES ---
async def calculate_match_factor(state: EvaluationState):
    structured_llm = llm.with_structured_output(RequirementMatch)
    
    prompt = ChatPromptTemplate.from_template(
        "You are an expert HR auditor. Critically analyze the Resume against the Job Description (JD).\n"
        "Calculate an overall requirement matching factor percentage (0-100) based on core skills, experience level, education, and domain exposure.\n"
        "Provide a clear justification, strengths, and primary gaps.\n\n"
        "Resume:\n{resume_text}\n\n"
        "Job Description:\n{job_description}"
    )
    chain = prompt | structured_llm
    res = await chain.ainvoke({"resume_text": state["resume_text"], "job_description": state["job_description"]})
    return {"match_factor": res.model_dump()}

async def analyze_skills(state: EvaluationState):
    structured_llm = llm.with_structured_output(SkillsAnalysis)
    
    prompt = ChatPromptTemplate.from_template(
        "Compare the following resume to the Job Description (JD).\n"
        "Extract matched and missing skills exactly adhering to the requested schema layout.\n\n"
        "Resume:\n{resume_text}\n\n"
        "Job Description:\n{job_description}"
    )
    chain = prompt | structured_llm
    res = await chain.ainvoke({"resume_text": state["resume_text"], "job_description": state["job_description"]})
    return {"skills": res.model_dump()}

async def analyze_gaps(state: EvaluationState):
    structured_llm = llm.with_structured_output(GapsAnalysis)
    
    prompt = ChatPromptTemplate.from_template(
        "Identify specific technical, soft skill, and experience gaps between this resume and the target JD.\n\n"
        "Resume:\n{resume_text}\n\n"
        "Job Description:\n{job_description}"
    )
    chain = prompt | structured_llm
    res = await chain.ainvoke({"resume_text": state["resume_text"], "job_description": state["job_description"]})
    return {"gaps": res.model_dump()}

async def generate_recommendations(state: EvaluationState):
    structured_llm = llm.with_structured_output(RecommendationsList)
    
    prompt = ChatPromptTemplate.from_template(
        "Based precisely on the skills analysis and gaps analysis provided below, provide actionable resume edits and upskilling suggestions.\n\n"
        "Skills Analysis:\n{skills}\n\n"
        "Gaps Analysis:\n{gaps}"
    )
    chain = prompt | structured_llm
    res = await chain.ainvoke({"skills": state["skills"], "gaps": state["gaps"]})
    return {"recommendations": res.model_dump()}

async def compile_report(state: EvaluationState):
    prompt = ChatPromptTemplate.from_template(
        "Synthesize the following evaluation analytics into a polished, executive-level Markdown report.\n"
        "Start the report with a prominent section displaying the Requirement Match Factor Score, followed by its Details and Justification.\n"
        "Then, format the remaining skills, gaps, and recommendation lists neatly using headers and bullet points.\n\n"
        "Match Factor Metrics:\n{match_factor}\n\n"
        "Skills Analytics:\n{skills}\n\n"
        "Gaps Evaluation:\n{gaps}\n\n"
        "Actionable Recommendations:\n{recommendations}"
    )
    chain = prompt | llm
    res = await chain.ainvoke({
        "match_factor": state["match_factor"],
        "skills": state["skills"],
        "gaps": state["gaps"],
        "recommendations": state["recommendations"]
    })
    return {"final_report": res.content or ""}


# --- 4. CHAINLIT WORKFLOW CONTROLLER ---
@cl.on_chat_start
async def start_evaluation():
    if not OPENAI_API_KEY:
        await cl.Message(content="❌ **Configuration Error**: `OPENAI_API_KEY` could not be found. Check your local `.env` file configuration setup.").send()
        return

    if llm is None:
        await cl.Message(content="❌ **Configuration Error**: The OpenAI client could not be initialized. Please verify the API key and model name.").send()
        return

    files = None
    while not files:
        files = await cl.AskFileMessage(
            content="👋 Welcome! Please upload your resume in **PDF format** to start processing with OpenAI.",
            accept=["application/pdf"],
            max_size_mb=10
        ).send()

    resume_file = files[0]

    try:
        with open(resume_file.path, "rb") as f:
            pdf_reader = pypdf.PdfReader(f)
            resume_text = "".join([page.extract_text() for page in pdf_reader.pages])
        
        if not resume_text.strip():
            await cl.Message(content="⚠️ **Parsing Alert**: The PDF upload appears to be empty or unreadable text. Please try another file version.").send()
            return
            
        cl.user_session.set("resume_text", resume_text)
        await cl.Message(
            content="✅ **Resume processed successfully!** Now, please copy and paste the full text of the **Job Description** below to begin."
        ).send()
        
    except Exception as e:
        await cl.Message(content=f"❌ **Failed to process PDF file**: {str(e)}").send()


@cl.on_message
async def handle_job_description(message: cl.Message):
    print("🔍 DEBUG: handle_job_description called")
    resume_text = cl.user_session.get("resume_text")
    job_description = message.content
    print(f"🔍 DEBUG: resume_text length={len(resume_text) if resume_text else 0}, jd length={len(job_description)}")

    if not resume_text:
        await cl.Message(content="⚠️ **Session Error**: Resume data was missing. Please refresh the browser window to start over.").send()
        return

    print("🔍 DEBUG: Sending requirement received message")
    await cl.Message(content="✅ **Job requirements received!** Starting analysis...").send()

    status_msg = cl.Message(content=f"⚙️ **Initializing LangGraph pipeline with {OPENAI_MODEL}...**")
    await status_msg.send()
    print("🔍 DEBUG: Status message sent")

    inputs = {
        "resume_text": resume_text,
        "job_description": job_description
    }

    try:
        print("🔍 DEBUG: Starting processing messages")
        await cl.Message(content="⏳ **Processing started...**").send()
        
        await cl.Message(content="🔄 Analyzing skills match...").send()
        await cl.Message(content="🔄 Evaluating experience gaps...").send()
        await cl.Message(content="🔄 Generating recommendations...").send()
        await cl.Message(content="🔄 Compiling final report...").send()
        
        print("🔍 DEBUG: Invoking LangGraph app")
        # Process via LangGraph compile framework instance
        final_state = await app.ainvoke(inputs)
        print("🔍 DEBUG: LangGraph invocation complete")
        final_report = final_state.get("final_report", "⚠️ Empty evaluation report returned.")

        output_path = Path(__file__).parent / "resume_analysis_report.md"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(final_report)

        print("🔍 DEBUG: Sending completion messages")
        await cl.Message(content="✅ **Analysis complete!** Here's your detailed report:").send()
        await cl.Message(content=final_report).send()
        await cl.Message(content=f"💾 Analysis saved to `{output_path.name}` in the project directory.").send()
        print("🔍 DEBUG: All messages sent successfully")

    except Exception as e:
        print(f"🔍 DEBUG: Exception caught: {type(e).__name__}: {str(e)}")
        error_trace = traceback.format_exc()
        print(f"🔍 DEBUG: Traceback:\n{error_trace}")
        await cl.Message(
            content=(
                f"❌ **Pipeline Execution Crashed!**\n\n"
                f"**Error Message:** `{str(e)}`\n\n"
                f"**Python Stack Trace:**\n```python\n{error_trace}\n```"
            )
        ).send()


# --- 5. BUILD THE GRAPH ---
workflow = StateGraph(EvaluationState)
workflow.add_node("calculate_match_factor", calculate_match_factor)
workflow.add_node("analyze_skills", analyze_skills)
workflow.add_node("analyze_gaps", analyze_gaps)
workflow.add_node("generate_recommendations", generate_recommendations)
workflow.add_node("compile_report", compile_report)

workflow.add_edge(START, "calculate_match_factor")
workflow.add_edge("calculate_match_factor", "analyze_skills")
workflow.add_edge("analyze_skills", "analyze_gaps")
workflow.add_edge("analyze_gaps", "generate_recommendations")
workflow.add_edge("generate_recommendations", "compile_report")
workflow.add_edge("compile_report", END)

app = workflow.compile()


# # --- 6. APPLICATION RUNNER ENTRYPOINT ---
# if __name__ == "__main__":
#     import uvicorn
#     host = os.getenv("HOST", "127.0.0.1")
#     port = int(os.getenv("PORT", "8000"))
#     print(f"Starting Chainlit app at http://{host}:{port}/")
#     uvicorn.run("chainlit.server:app", host=host, port=port, reload=False)