
import os

# Stop RAGAS sending usage telemetry; must be set before ragas is imported.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import pandas as pd

from rag_pipeline import RAGPipeline
from datasets import Dataset
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_ollama import ChatOllama, OllamaEmbeddings

# RAGAS
from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy,ContextPrecision, ContextRecall, AnswerCorrectness #,answer_similarity

from datasets import Dataset
from ragas.run_config import RunConfig

IS_OLLAMA_IN_USE=True
EMBEDDING_MODEL = "nomic-embed-text"
JUDGE_MODEL = "gemma4"     # Stronger model for evaluation
evaluation_results = []

EVALUATION_QUESTIONS = [
    {
        "question": "What is RAG and what are its main components?",
        "ground_truth": "RAG (Retrieval-Augmented Generation) is a technique that enhances LLM responses by incorporating external knowledge. Its main components are: 1) Indexing Phase where documents are chunked and embedded into a vector database, 2) Retrieval Phase where the user query is embedded and similar chunks are retrieved, and 3) Generation Phase where the LLM generates an answer using the retrieved context."
    },
    {
        "question": "What is the difference between ChromaDB and Pinecone?",
        "ground_truth": "ChromaDB is an open-source vector database that is easy to use and great for prototyping, supporting local and cloud deployment with built-in metadata filtering. Pinecone is a fully managed, highly scalable vector database with low-latency queries even at billions of vectors and enterprise-grade security and compliance."
    },
    {
        "question": "Explain Chain-of-Thought prompting.",
        "ground_truth": "Chain-of-Thought (CoT) prompting is a technique that asks the model to show its reasoning step-by-step. It significantly improves performance on complex tasks. An example prompt might be 'Let's think step by step...'. This helps the model break down complex problems into manageable steps."
    },
    {
        "question": "What is RLHF and how does it work?",
        "ground_truth": "RLHF (Reinforcement Learning from Human Feedback) is a technique to align LLMs with human preferences. It involves three steps: 1) Supervised Fine-Tuning (SFT) on high-quality demonstrations, 2) Reward Model Training using human comparisons of outputs, and 3) PPO Optimization to maximize the reward while staying close to the original model using KL penalty."
    },
    {
        "question": "What are the RAGAS evaluation metrics for RAG systems?",
        "ground_truth": "RAGAS provides four main metrics: 1) Faithfulness - measures if the answer is grounded in the context, 2) Answer Relevancy - measures if the answer is relevant to the question, 3) Context Precision - measures if relevant documents are ranked higher, and 4) Context Recall - measures if the context contains all needed information."
    },
    {
        "question": "What is LoRA and why is it useful for fine-tuning?",
        "ground_truth": "LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning method that adds small trainable matrices to attention layers instead of updating all model parameters. It's useful because it requires significantly less compute resources than full fine-tuning and reduces the risk of catastrophic forgetting. QLoRA is a variant that uses quantization for even more reduced memory usage."
    },
    {
        "question": "What are the key components of an LLM agent?",
        "ground_truth": "LLM agent key components include: 1) Planning/Reasoning using patterns like ReAct (Reasoning + Acting), Chain-of-thought, or Tree-of-thought, 2) Tool Use through function calling for web search, code execution, API calls, and file operations, and 3) Memory including short-term (conversation history), long-term (vector stores), and working memory (scratchpads for intermediate results)."
    },
    {
        "question": "What are the different chunking strategies for RAG?",
        "ground_truth": "Chunking strategies include: 1) Fixed-Size Chunking by character or token count, 2) Recursive Character Splitting using hierarchy of separators, 3) Semantic Chunking using embeddings to find natural breakpoints, 4) Document-Structure Aware chunking using headers and sections, and 5) Agentic Chunking using LLM to determine optimal boundaries. Typical chunk sizes are 256-1024 tokens with 10-20% overlap."
    },
    {
        "question": "How many parameters does GPT-3 have?",
        "ground_truth": "GPT-3 has 175 billion parameters. GPT-4 is estimated to have over 1 trillion parameters."
    },
    {
        "question": "What is the ReAct pattern in LLM agents?",
        "ground_truth": "ReAct is an agent pattern that combines Reasoning + Acting in interleaved steps. It allows the agent to reason about what action to take, execute the action, observe the result, and then reason about the next step. This pattern helps agents complete multi-step tasks by alternating between thinking and doing."
    }
]

# Define metrics to evaluate
metrics = [
    Faithfulness(),        # Is answer grounded in context?
    AnswerRelevancy(),    # Is answer relevant to question?
    ContextPrecision(),   # Are relevant docs ranked higher?
    ContextRecall(),      # Does context have all needed info?
    AnswerCorrectness()  # Is answer factually correct?
    #answer_similarity    # Semantic similarity to ground truth
]

def query_rag_for_each_gt():
    for i, item in enumerate(EVALUATION_QUESTIONS, 1):
        print(f"Processing question {i}/{len(EVALUATION_QUESTIONS)}: {item['question'][:50]}...")
    
        # Run RAG
        rag = RAGPipeline()
        result = rag.query(item["question"])
    
        # Add ground truth
        result["ground_truth"] = item["ground_truth"]
    
        evaluation_results.append(result)
        print(f"\n✅ Processed all {len(evaluation_results)} questions")

def prepare_ragas_evaluation_data():
   ragas_data = {
    "question": [r["question"] for r in evaluation_results],
    "answer": [r["answer"] for r in evaluation_results],
    "contexts": [r["contexts"] for r in evaluation_results],
    "ground_truth": [r["ground_truth"] for r in evaluation_results]
    }

    # Create HuggingFace Dataset
   ragas_dataset = Dataset.from_dict(ragas_data)

   print("✅ RAGAS Dataset created")
   print(f"   Columns: {ragas_dataset.column_names}")
   print(f"   Size: {len(ragas_dataset)} samples")
   return ragas_dataset

def run_ragas_evaluation():
    judge_llm = ChatOllama(model=JUDGE_MODEL) if IS_OLLAMA_IN_USE else ChatOpenAI(model=JUDGE_MODEL, temperature=0)

    query_rag_for_each_gt()
    ragas_dataset = prepare_ragas_evaluation_data()

    run_config = RunConfig(
        timeout=900,
        max_retries=2,
        max_workers=2,
        max_wait=180
    )

    results = evaluate(
    dataset=ragas_dataset,
    metrics=metrics,
    run_config=run_config,
    llm=judge_llm,
    embeddings=OllamaEmbeddings(model=EMBEDDING_MODEL) if IS_OLLAMA_IN_USE else OpenAIEmbeddings(model=EMBEDDING_MODEL))
    print("✅ Evaluation complete!")

    results_df = results.to_pandas()

     # Save results to CSV
    results_df.to_csv("ragas_evaluation_results.csv", index=False)
    print("\n✅ Results saved to 'ragas_evaluation_results.csv'")

    # print("📊 Detailed Results per Question:\n")
    # display_df = results_df[['question', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']].copy()
    # display_df['question'] = display_df['question'].str[:50] + '...'
    # display_df

def display_results():
    results_df = pd.read_csv("ragas_evaluation_results.csv")
    print("📊 Detailed Results per Question:\n")
    
    # Select available columns
    available_cols = [col for col in ['question', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall'] 
                      if col in results_df.columns]
    
    if not available_cols:
        print("Available columns:", results_df.columns.tolist())
        print(results_df)
        return
    
    display_df = results_df[available_cols].copy()
    if 'question' in display_df.columns:
        display_df['question'] = display_df['question'].astype(str).str[:50] + '...'
    print(display_df)
    
   

if __name__ == "__main__":
    run_ragas_evaluation()
    display_results()
