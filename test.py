import json
import requests
import math
import time

INDEX_URL = "http://localhost:8001"
SEARCH_URL = "http://localhost:8002/search"
QDRANT_URL = "http://localhost:6333/collections/evaluation"

def run_indexing():
    print("🚀 Фаза 1: Стабильная индексация...")
    raw_data = json.load(open("data/Go Nova.json", "r", encoding="utf-8"))
    
    # 1. Получаем чанки
    res = requests.post(f"{INDEX_URL}/index", json={
        "data": {"chat": raw_data["chat"], "new_messages": raw_data["messages"], "overlap_messages": []}
    })
    print(f"Статус: {res.status_code}")
    print(f"Ответ: {res.text[:500]}")

    chunks = res.json()["results"]
    texts = [c["page_content"] for c in chunks]

    # 2. Получаем НАСТОЯЩИЕ Sparse-вектора от твоего Index Service
    print("Вычисляем Sparse-вектора локально...")
    sparse_res = requests.post(f"{INDEX_URL}/sparse_embedding", json={"texts": texts})
    sparse_vectors = sparse_res.json()["vectors"]

    # 3. Пересоздаем коллекцию
    requests.delete(QDRANT_URL)
    time.sleep(1) # Даем Qdrant "продышаться"
    
    init_body = {
        "vectors": {"dense": {"size": 1024, "distance": "Cosine"}},
        "sparse_vectors": {"sparse": {"modifier": "idf"}}
    }
    requests.put(QDRANT_URL, json=init_body)

    # 4. Заливаем данные
    points = []
    for i, chunk in enumerate(chunks):
        points.append({
            "id": i,
            "vector": {
                "dense": [0.0] * 1024, # Заглушка (Search сам вызовет внешнюю модель)
                "sparse": {
                    "indices": sparse_vectors[i]["indices"],
                    "values": sparse_vectors[i]["values"]
                }
            },
            "payload": {
                "page_content": chunk["page_content"],
                "metadata": {"message_ids": chunk["message_ids"]}
            }
        })
    
    requests.put(f"{QDRANT_URL}/points?wait=true", json={"points": points})
    print(f"✅ Индексация завершена. В базе {len(points)} точек.\n")
    return True

# ... функция run_evaluation остается такой же (из предыдущего сообщения) ...
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_evaluation():
    # --- НАСТРОЙКА К ---
    K = 3  
    # ------------------
    
    print(f"📊 Фаза 2: Оценка качества (Top-{K})...")
    questions = load_json("data/ground_truth.json")
    
    total = len(questions)
    hits = 0
    sum_ndcg = 0.0

    for item in questions:
        q = item["question"]
        expected = item["expected_id"]
        
        payload = {"question": {"text": q}}
        try:
            res = requests.post(SEARCH_URL, json=payload)
            # Берем только первые K результатов
            all_found_ids = res.json()["results"][0]["message_ids"]
            found_ids = all_found_ids[:K] 
            
            if expected in found_ids:
                hits += 1
                # Индекс в отфильтрованном списке (от 1 до K)
                rank = found_ids.index(expected) + 1
                sum_ndcg += 1.0 / math.log2(rank + 1)
                print(f"  [OK] Позиция {rank}: {q[:50]}...")
            else:
                print(f"  [FAIL] Не найдено в топ-{K}: {q[:50]}...")
        except Exception as e:
            print(f"  [ERR] Ошибка на вопросе '{q}': {e}")

    recall = hits / total
    ndcg = sum_ndcg / total
    final_score = recall * 0.8 + ndcg * 0.2

    print("\n" + "="*30)
    print(f"РЕЗУЛЬТАТЫ (K={K}) НА {total} ВОПРОСАХ:")
    print(f"Recall@{K}: {recall:.4f}")
    print(f"nDCG@{K}:   {ndcg:.4f}")
    print(f"ИТОГОВЫЙ SCORE: {final_score:.4f}")
    print("="*30)

if __name__ == "__main__":
    if run_indexing():
        run_evaluation()