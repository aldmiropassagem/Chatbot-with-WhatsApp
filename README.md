# Chatbot TCC (Protótipo IA/ML)

## Requisitos
- Python 3.11+
- Criar e preencher .env (copiar de .env.example e ajustar tokens/URL)

## Instalação
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

## Treino
python scripts/train.py

## Servidor (webhook)
uvicorn app.main:app --reload

## Exposição
Exponha http://localhost:8000/webhook e cadastre a URL no provedor de WhatsApp (usar VERIFY_TOKEN do .env)

## Avaliação offline
python scripts/evaluate.py
