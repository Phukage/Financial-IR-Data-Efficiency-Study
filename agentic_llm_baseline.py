"""Agentic LLM baseline extracted from notebook source cells. See docs/BASELINE.md."""


# Original notebook source cell 3
import asyncio
import csv
import json
import os
import traceback
from typing import Dict, List

import tiktoken
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel
from tqdm.asyncio import tqdm





import argparse
import httpx

client = None
openai_client = None
databricks_client = None
DATABRICKS_ENDPOINT = None
chunk_ranking_path = None
document_ranking_path = None


def normalize_message_content(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict)).strip()
    raise ValueError("Unsupported response message content")



# Original notebook source cell 8
class Format(BaseModel):
    answer: List[int]


# Original notebook source cell 12
def load_evaluation_data(filepath: str) -> List[Dict]:
    """Load evaluation data from JSONL file"""
    data = []
    total_count = 0
    print(f"📁 Loading data from: {filepath}")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                total_count += 1
                item = json.loads(line.strip())
                data.append(item)
    except FileNotFoundError:
        print(f"❌ File not found: {filepath}")
        return []
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return []
    
    print(f"✅ Total items loaded: {len(data)}")
    return data


# Original notebook source cell 14
def create_chunk_prompt_top_k(question: str, chunks: List[str], chunk_indices: List[int], k: int = 10) -> str:
    """Ask model to select and rank only top-k most relevant chunks"""
    # Use k if chunks length > 10, else use chunks length
    actual_k = k if len(chunks) > 10 else len(chunks)
    
    prompt = f"""Identify the {actual_k} most relevant text chunks for answering this question, then rank them in order of relevance (best first).
Question: {question}
Text chunks:
"""
    for i, (chunk, orig_idx) in enumerate(zip(chunks, chunk_indices)):
        prompt += f"[Chunk Index {orig_idx}] {chunk}\n"
    prompt += f"""
Task: Select and rank the {actual_k} most relevant chunks among the given text chunks.
- Put the BEST chunk first
- Put the 2nd best chunk second  
- Continue until you have ranked your top {actual_k} chunks
Response Format: [1st_most_relevant_index, 2nd_most_relevant_index, ..., {actual_k}th_most_relevant_index]"""
   
    return prompt


# Original notebook source cell 16
import traceback
from typing import List, Dict

async def get_model_response_http(messages: List[Dict], model: str = "databricks-gpt-oss-120b", semaphore: asyncio.Semaphore = None) -> List[int]:
    """Send messages to Databricks endpoint and parse response into ranking list"""
    async with semaphore:  # limit concurrency
        system_message = {"role": "system", "content": "You are a helpful financial analyst."}
        full_messages = [system_message] + messages

        try:
            # 1. Call Databricks endpoint
            payload = {"messages": full_messages, "model": model}
            response = await databricks_client.post(DATABRICKS_ENDPOINT, json=payload)
            response.raise_for_status()  # raise error if not 200 OK

            # 2. Extract raw text from response
            raw_output = response.json()["choices"][0]["message"]["content"]
            
            # 3. (Optional) Use OpenAI to normalize into a list of ints
            extraction_response = await openai_client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=[
                    {"role": "user", "content": f"Extract the ranking list from this text. Return only the numbers in order as a list: {raw_output}"}
                ],
                response_format=Format,
            )
            return extraction_response.choices[0].message.parsed.answer

        except Exception as e:
            traceback.print_exc()
            print(f"❌ Error getting model response: {e}")
            return []



# Original notebook source cell 17
async def get_model_response(messages: List[Dict], model: str = "databricks-gpt-oss-120b", semaphore: asyncio.Semaphore = None) -> List[int]:
    """Get response from the model with financial analyst system prompt"""
    async with semaphore:
        system_message = {"role": "system", "content": "You are a helpful financial analyst."}
        
        full_messages = [system_message] + messages
        
        try:
            response = await client.chat.completions.create(
                messages=full_messages,
                model=model,
            )
            # Get the raw text response
            raw_output = normalize_message_content(response.choices[0].message.content)
            
            # Use OpenAI to extract structured ranking
            extraction_response = await openai_client.beta.chat.completions.parse(
                model="gpt-4o-mini",
                messages=[
                    {"role": "user", "content": f"Extract the ranking list from this text. Return only the numbers in order as a list: {raw_output}"}
                ],
                response_format=Format,
            )
            
            return extraction_response.choices[0].message.parsed.answer
            
        except Exception as e:
            traceback.print_exc()
            print(f"❌ Error getting model response: {e}")
            # Return default ranking based on number of items expected
            return []


# Original notebook source cell 19
def extract_ranking_from_response(response: List[int], num_items: int) -> List[int]:
    """Extract ranking list from model response"""
    # Ensure we have the right number of items
    if len(response) >= num_items:
        return response[:num_items]
    else:
        # Pad with default values if needed
        padded = response + list(range(len(response), num_items))
        return padded[:num_items]


# Original notebook source cell 21
async def process_chunk_ranking_two_stage(messages: List[Dict], semaphore: asyncio.Semaphore, query_id: str) -> List[int]:
    """Process chunk ranking with multi-stage approach for high token count cases"""
    try:
        # Check if this is a high token case by examining the message content
        encoding = tiktoken.get_encoding("cl100k_base")
        content = messages[0].get('content', '')
        token_count = len(encoding.encode(content))
        
        if token_count > 60000:
            
            # Extract question and chunks from the message content
            # Find question
            question_start = content.find('Question:')
            question_end = content.find('\n', question_start)
            if question_start != -1 and question_end != -1:
                question = content[question_start + len('Question:'):question_end].strip()
            else:
                question = None
            
            # Find chunks using regex-like pattern matching
            chunks = []
            chunk_indices = []
            
            import re
            # Pattern to match [Chunk Index N] followed by content until next [Chunk Index] or Task:
            chunk_pattern = r'\[Chunk Index (\d+)\]\s*([\s\S]*?)(?=\[Chunk Index|Task:|$)'
            matches = re.findall(chunk_pattern, content)
            
            for i, match in enumerate(matches):
                orig_idx = int(match[0])
                chunk_content = match[1].strip()
                
                # Clean up chunk content - remove any task instructions that might be caught
                if 'Task:' in chunk_content:
                    chunk_content = chunk_content.split('Task:')[0].strip()
                
                if chunk_content:
                    chunks.append(chunk_content)
                    chunk_indices.append(orig_idx)
            
            if not question or not chunks:
                print("⚠️ Could not parse question and chunks, falling back to normal processing")
                response = await get_model_response(messages, semaphore=semaphore)
                predicted_ranking = extract_ranking_from_response(response, 10)
            else:
                # Split chunks into three parts
                third_point_1 = len(chunks) // 3
                third_point_2 = (len(chunks) * 2) // 3

                # First third
                first_third_chunks = chunks[:third_point_1]
                first_third_indices = chunk_indices[:third_point_1]
                first_prompt = create_chunk_prompt_top_k(question, first_third_chunks, first_third_indices, k=10)
                first_messages = [{"role": "user", "content": first_prompt}]
                first_response = await get_model_response(first_messages, semaphore=semaphore)
                first_top_3 = extract_ranking_from_response(first_response, 10)

                # Second third
                second_third_chunks = chunks[third_point_1:third_point_2]
                second_third_indices = chunk_indices[third_point_1:third_point_2]
                second_prompt = create_chunk_prompt_top_k(question, second_third_chunks, second_third_indices, k=10)
                second_messages = [{"role": "user", "content": second_prompt}]
                second_response = await get_model_response(second_messages, semaphore=semaphore)
                second_top_3 = extract_ranking_from_response(second_response, 10)

                # Third third
                third_third_chunks = chunks[third_point_2:]
                third_third_indices = chunk_indices[third_point_2:]
                third_prompt = create_chunk_prompt_top_k(question, third_third_chunks, third_third_indices, k=10)
                third_messages = [{"role": "user", "content": third_prompt}]
                third_response = await get_model_response(third_messages, semaphore=semaphore)
                third_top_4 = extract_ranking_from_response(third_response, 10)

                # Combine top results from each third
                combined_indices = first_top_3 + second_top_3 + third_top_4
                combined_chunks = []

                # Get chunks for the combined indices while preserving original indices
                for idx in combined_indices:
                    if idx in chunk_indices:
                        chunk_pos = chunk_indices.index(idx)
                        combined_chunks.append(chunks[chunk_pos])

                final_prompt = create_chunk_prompt_top_k(question, combined_chunks, combined_indices, k=10)
                final_messages = [{"role": "user", "content": final_prompt}]
                final_response = await get_model_response(final_messages, semaphore=semaphore)
                predicted_ranking = extract_ranking_from_response(final_response, 10)
                
        else:
            # Normal single-stage processing
            response = await get_model_response(messages, semaphore=semaphore)
            predicted_ranking = extract_ranking_from_response(response, 10)
        
        return predicted_ranking
    except Exception as e:
        traceback.print_exc()
        print(f"❌ Error processing chunk ranking item: {e}")
        return []


# Original notebook source cell 23
async def process_single_item(messages: List[Dict], num_items: int, semaphore: asyncio.Semaphore) -> List[int]:
    """Process a single evaluation item"""
    try:
        # Get model response
        response = await get_model_response(messages, semaphore=semaphore)
        
        # Extract ranking from response
        predicted_ranking = extract_ranking_from_response(response, num_items)
        
        return predicted_ranking
        
    except Exception as e:
        print(f"❌ Error processing item: {e}")
        return []


# Original notebook source cell 25
async def evaluate_chunk_ranking(data_path: str, semaphore: asyncio.Semaphore) -> List[Dict]:
    """Evaluate chunk ranking task and return submission data"""
    print("\n🔍 CHUNK RANKING EVALUATION")
    print("="*50)
    data = load_evaluation_data(data_path)
    
    if not data:
        print("❌ No data loaded for chunk ranking")
        return []
    
    print(f"🎯 Evaluating {len(data)} chunk ranking items...")
    
    # Create tasks for concurrent processing
    tasks = []
    submission_data = []
    for idx, item in enumerate(data):
        messages = item['messages']
        query_id = item['_id']  # Use original _id from data
        # Use multi-stage chunk ranking process for high token cases
        task = process_chunk_ranking_two_stage(messages, semaphore, query_id)
        tasks.append((task, query_id))
    
    # Process all tasks with progress bar
    results_list = []
    for task_tuple in tqdm(tasks, desc="🔄 Processing chunk ranking", leave=False):
        task, query_id = task_tuple
        result = await task
        if result:
            results_list.append((result, query_id))
            # Add top 5 results to submission data
            for rank, doc_idx in enumerate(result[:5]):
                submission_data.append({'sample_id': query_id, 'target_index': doc_idx})
    
    print(f"✅ Completed {len(results_list)} chunk ranking tasks")
    print(f"📊 Generated {len(submission_data)} submission entries")
    return submission_data


# Original notebook source cell 26
async def evaluate_document_ranking(data_path: str, semaphore: asyncio.Semaphore) -> List[Dict]:
    """Evaluate document ranking task and return submission data"""
    print("\n📄 DOCUMENT RANKING EVALUATION")
    print("="*50)
    data = load_evaluation_data(data_path)
    
    if not data:
        print("❌ No data loaded for document ranking")
        return []
    
    print(f"🎯 Evaluating {len(data)} document ranking items...")
    
    # Create tasks for concurrent processing
    tasks = []
    submission_data = []
    for idx, item in enumerate(data):
        messages = item['messages']
        query_id = item['_id']  # Use original _id from data
        task = process_single_item(messages, 10, semaphore)
        tasks.append((task, query_id))
    
    # Process all tasks with progress bar
    results_list = []
    for task_tuple in tqdm(tasks, desc="🔄 Processing document ranking", leave=False):
        task, query_id = task_tuple
        result = await task
        if result:
            results_list.append((result, query_id))
            # Add top 5 results to submission data
            for rank, doc_idx in enumerate(result[:5]):
                submission_data.append({'sample_id': query_id, 'target_index': doc_idx})
    
    print(f"✅ Completed {len(results_list)} document ranking tasks")
    print(f"📊 Generated {len(submission_data)} submission entries")
    return submission_data


# Original notebook source cell 28
def save_submission_csv(submission_data: List[Dict], filename: str):
    """Save submission data to CSV file in the required format"""
    try:
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['sample_id', 'target_index'])
            
            for entry in submission_data:
                writer.writerow([entry['sample_id'], entry['target_index']])
        
        print(f"💾 Submission file saved to {filename}")
        print(f"📊 Total entries: {len(submission_data)}")
    except Exception as e:
        print(f"❌ Error saving submission file: {e}")


# Original notebook source cell 32
async def main():
    """Main evaluation function"""
    print("\n" + "="*60)
    print("🏆 KAGGLE RANKING EVALUATION PIPELINE")
    print("="*60)
    print("🤖 Model: databricks-gpt-oss-120b")
    print("👨‍💼 System Prompt: You are a helpful financial analyst.")
    print("📄 Output: CSV submission file only")
    print("🔄 Concurrency: 1 simultaneous request")
    print("="*60)
    
    # Create semaphore for limiting concurrent requests
    semaphore = asyncio.Semaphore(1)
    
    # Check files exist before starting
    if not os.path.exists(chunk_ranking_path) or not os.path.exists(document_ranking_path):
        print("❌ Required data files not found. Please check the file paths.")
        return
    
    # Evaluate chunk ranking and document ranking concurrently
    print("\n🚀 Starting evaluation...")
    chunk_task = evaluate_chunk_ranking(chunk_ranking_path, semaphore)
    doc_task = evaluate_document_ranking(document_ranking_path, semaphore)
    
    # Wait for both evaluations to complete
    print("\n⏳ Running both evaluations concurrently...")
    chunk_submission, doc_submission = await asyncio.gather(chunk_task, doc_task)
    
    # Combine submission data
    all_submission_data = chunk_submission + doc_submission
    
    # Save submission CSV
    save_submission_csv(all_submission_data, './kaggle_submission.csv')
    
    print("\n" + "="*60)
    print("🎊 EVALUATION COMPLETE!")
    print("="*60)
    print(f"🔍 Chunk ranking entries: {len(chunk_submission):,}")
    print(f"📄 Document ranking entries: {len(doc_submission):,}")
    print(f"📊 Total submission entries: {len(all_submission_data):,}")
    print(f"💾 Submission file: kaggle_submission.csv")
    print("\n🚀 Ready for Kaggle submission!")
    print("="*60)


async def run_cli(args):
    global client, openai_client, databricks_client, DATABRICKS_ENDPOINT
    global chunk_ranking_path, document_ranking_path, get_model_response
    load_dotenv()
    required = ["DATABRICKS_TOKEN", "OPENAI_API_KEY", "DATABRICKS_ENDPOINT"]
    if args.transport == "sdk":
        required.append("DATABRICKS_BASE_URL")
    missing = [key for key in required if not os.environ.get(key)]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    chunk_ranking_path = args.chunk_data
    document_ranking_path = args.document_data
    DATABRICKS_ENDPOINT = os.environ["DATABRICKS_ENDPOINT"]
    async with AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"]) as extraction_client:
        openai_client = extraction_client
        if args.transport == "http":
            get_model_response = get_model_response_http
            async with httpx.AsyncClient(timeout=60.0, headers={
                "Authorization": "Bearer " + os.environ["DATABRICKS_TOKEN"],
                "Content-Type": "application/json",
            }) as http_client:
                databricks_client = http_client
                await main()
        else:
            async with AsyncOpenAI(api_key=os.environ["DATABRICKS_TOKEN"],
                                   base_url=os.environ["DATABRICKS_BASE_URL"]) as sdk_client:
                client = sdk_client
                await main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-data", required=True)
    parser.add_argument("--document-data", required=True)
    parser.add_argument("--transport", choices=["http", "sdk"], default="http")
    asyncio.run(run_cli(parser.parse_args()))
