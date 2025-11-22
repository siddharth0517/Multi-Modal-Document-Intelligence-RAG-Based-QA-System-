import os
import json
from openai import OpenAI
import config

class LLMQA:
    def __init__(self):
        print(f"Initializing OpenRouter Client with model: {config.LLM_MODEL}")
        
        if not config.OPENROUTER_API_KEY:
            raise ValueError("API Key missing. Please check your .env file.")
            
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=config.OPENROUTER_API_KEY,
        )
        self.model = config.LLM_MODEL

    def generate_answer_with_citations(self, query, search_results):
        """
        Generates an answer using RAG and extracts citations + reasoning.
        """
        
        # 1. Context Construction
        context_pieces = []
        for i, res in enumerate(search_results):
            chunk = res['chunk']
            # Label the source clearly for the LLM
            context_pieces.append(f"[Source ID: {i+1}] (Type: {chunk['type']}, Source: {chunk['source']})\n{chunk['content']}")
        
        context_text = "\n\n---\n\n".join(context_pieces)
        
        # 2. The Prompt
        system_prompt = (
            "You are an expert financial analyst assistant. "
            "Answer the user's question strictly based on the provided context blocks. "
            "If the answer is not in the context, state that you don't know. "
            "Cite your sources by referring to the Source ID (e.g., [Source ID: 1])."
        )
        
        user_prompt = f"""
        Context Information:
        {context_text}

        User Question: {query}
        """

        try:
            # 3. API Call with Reasoning
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                extra_body={"reasoning": {"enabled": True}},
                temperature=0.4 # Keep it factual
            )
            
            # 4. Extract Response & Reasoning
            answer = response.choices[0].message.content
            
            # Try to get reasoning details if provided by the model
            reasoning = "No specific reasoning trace provided by model."
            try:
                # Some OpenRouter models return reasoning in different fields
                if hasattr(response.choices[0].message, 'reasoning'):
                    reasoning = response.choices[0].message.reasoning
                elif 'reasoning' in response.choices[0].message.model_extra:
                     reasoning = response.choices[0].message.model_extra['reasoning']
            except:
                pass

            # 5. Format Output
            citations = []
            for i, result in enumerate(search_results):
                chunk = result['chunk']
                citations.append({
                    'rank': i + 1,
                    'source': chunk['source'],
                    'type': chunk['type'],
                    'relevance_score': result['score']
                })

            return {
                'answer': answer,
                'reasoning': reasoning,
                'citations': citations,
                'context_used': len(search_results)
            }

        except Exception as e:
            print(f"LLM API Error: {e}")
            return {
                'answer': f"I encountered an error connecting to the AI model: {str(e)}",
                'reasoning': "Error occurred.",
                'citations': []
            }

# Fallback class if API fails heavily (optional)
class SimpleQA:
    def generate_answer_with_citations(self, query, search_results):
        return {
            'answer': "Simple QA Mode: API Key missing or Error. Showing raw context.",
            'reasoning': "N/A",
            'citations': []
        }

if __name__ == "__main__":
    # Quick Test
    qa = LLMQA()
    dummy_results = [{
        'chunk': {'content': 'Net profit was $5 billion.', 'source': 'Page 1', 'type': 'text'},
        'score': 0.9
    }]
    print(qa.generate_answer_with_citations("What was the profit?", dummy_results))