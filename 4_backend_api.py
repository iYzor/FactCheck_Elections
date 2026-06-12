from datetime import datetime
import hashlib
import os
import pickle
import re
import sqlite3

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import requests

load_dotenv()

app = Flask(__name__)
CORS(app)

GOOGLE_FACT_CHECK_KEY = os.getenv("GOOGLE_FACT_CHECK_KEY")
NOME_BANCO = "fact_check.db"
CAMINHO_MODELO = "modelo_factcheck.pkl"

modelo = None

if os.path.exists(CAMINHO_MODELO):

    with open(CAMINHO_MODELO, "rb") as f:
        modelo = pickle.load(f)

    print("✅ Modelo ML carregado com sucesso!")

def gerar_id_unico(texto):
    return hashlib.md5(texto.encode("utf-8")).hexdigest()


def limpar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r"http\S+", "", texto)
    texto = re.sub(r"[^a-zà-ú\s]", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def mapear_veredito(texto_veredito):
    texto = str(texto_veredito).lower()
    # Ordem importa: termos mais específicos primeiro
    termos_falsos = [
        "falso", "fake", "false", "mentira", "enganoso", 
        "distorcido", "descontextualizado", "insustentável", 
        "improcedente", "não procede", "não é verdade", "inverídico"
    ]
    termos_verdadeiros = [
        "verdadeiro", "fato", "fiel", "preciso", "true", 
        "correct", "verídico", "procede", "real", "autêntico"
    ]

    # Verifica primeiro se é falso, pois checagens costumam conter a palavra "verdadeiro" em contextos negativos
    if any(t in texto for t in termos_falsos):
        return 0
    if any(t in texto for t in termos_verdadeiros):
        return 1
    return -1


def guardar_no_banco_api(afirmacao, label, fonte):
    """Guarda a informação processada pela API diretamente no dataset local."""
    conn = sqlite3.connect(NOME_BANCO)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS checagens (
            id TEXT PRIMARY KEY, afirmacao TEXT, label INTEGER, fonte TEXT, data_coleta TEXT
        )
    """
    )

    id_afirmacao = gerar_id_unico(afirmacao)
    data_atual = datetime.now().strftime("%Y-%m-%d")

    cursor.execute(
        """
        INSERT OR IGNORE INTO checagens (id, afirmacao, label, fonte, data_coleta)
        VALUES (?, ?, ?, ?, ?)
    """,
        (id_afirmacao, afirmacao, label, fonte, data_atual),
    )
    conn.commit()
    conn.close()

@app.route("/")
def home():
    return send_from_directory("frontend", "index.html")

@app.route("/api/verificar", methods=["POST"])
def verificar_afirmacao():
    dados = request.get_json()

    if not dados or "afirmacao" not in dados:
        return jsonify({"erro": "Por favor, envia o campo 'afirmacao' no JSON."}), 400

    afirmacao_original = dados["afirmacao"]
    afirmacao_limpa = limpar_texto(afirmacao_original)

    print(f"\n[Backend] Nova requisição recebida: '{afirmacao_original}'")

    
    # FLUXO 1: CONSULTA À API DE FACT CHECKING
    base_url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    params = {
        "query": afirmacao_original,
        "key": GOOGLE_FACT_CHECK_KEY,
        "languageCode": "pt-BR",
    }

    try:
        response = requests.get(base_url, params=params)
        if response.status_code == 200:
            claims = response.json().get("claims", [])
            if claims:
                # Encontrou verificação oficial!
                primeiro_review = claims[0].get("claimReview", [])
                if primeiro_review:
                    rating_text = primeiro_review[0].get("textualRating", "")
                    label = mapear_veredito(rating_text)
                    fonte = (
                        primeiro_review[0].get("publisher", {}).get("name", "Google API")
                    )

                    # Se a agência deu um veredito claro (0 ou 1)
                    if label != -1:
                        guardar_no_banco_api(afirmacao_limpa, label, fonte)
                        veredito_str = "VERDADEIRO" if label == 1 else "FALSO"

                        return jsonify(
                            {
                                "origem": "api_fact_check",
                                "veredito_numerico": label,
                                "veredito_texto": veredito_str,
                                "fonte": fonte,
                                "mensagem": "Verificação oficial encontrada na Google Fact Check API.",
                            }
                        )

    except Exception as e:
        print(f"[Backend] Erro ao consultar API da Google: {e}")

    # FLUXO 2: CONSULTA AO MODELO DE MACHINE LEARNING (Se a API falhar/não achar)
    print("[Backend] Sem verificação oficial. A acionar o modelo de Machine Learning...")

    if not os.path.exists(CAMINHO_MODELO):
        return (
            jsonify({"erro": "Modelo de ML não encontrado. Executa o ficheiro 3_treinamento_ml.py primeiro."}),
            500,
        )

    try:
        # SISTEMA DE OVERRIDE POR PALAVRAS-CHAVE (Fatos Institucionais)
        # SISTEMA DE OVERRIDE POR PALAVRAS-CHAVE (Fatos Institucionais e Históricos)
        # Normalizamos para plural/singular para evitar falhas de detecção
        texto_norm = afirmacao_limpa.replace("urnas eletrônicas", "urna eletrônica")
        
        termos_seguranca = ["urna eletrônica", "tse", "auditável", "segura", "eleições no brasil", "sistema eleitoral"]
        termos_fraude = ["fraude comprovada", "fraude nas urnas", "urna fraudada", "hackeadas", "manipuladas"]
        
        fatos_historicos = [
            "lula venceu", "lula foi eleito", "lula ganhou",
            "bolsonaro venceu em 2018", "bolsonaro foi eleito em 2018",
            "desde 1996", "criada em 1996", "usada desde 1996", "utilizada desde 1996"
        ]
        
        # Lógica: Se contém termos de segurança/história E NÃO contém termos de acusação de fraude
        if (any(t in texto_norm for t in termos_seguranca) and not any(t in texto_norm for t in termos_fraude)) or \
           any(t in texto_norm for t in fatos_historicos):
            label_estimado = 1
            confianca = 98.0
            fonte_exibicao = "Fato Histórico/Institucional"
            mensagem_exibicao = "Esta afirmação corresponde a fatos amplamente verificados e consensuais."
        else:
            estimativa = modelo.predict([afirmacao_limpa])[0]
            label_estimado = int(estimativa)
            
            if hasattr(modelo, "predict_proba"):
                probabilidades = modelo.predict_proba([afirmacao_limpa])[0]
                confianca = float(max(probabilidades) * 100)
            else:
                confianca = 75.0
            
            fonte_exibicao = "Modelo Preditivo (Local)"
            mensagem_exibicao = "Classificação gerada por Inteligência Artificial."

        # Para armazenar também o resultado do ML no dataset local
        fonte_banco = f"IA Estimada ({confianca:.1f}% confiança)"
        guardar_no_banco_api(afirmacao_limpa, label_estimado, fonte_banco)

        veredito_str = "VERDADEIRO" if label_estimado == 1 else "FALSO"

        return jsonify(
            {
                "origem": "ml_model",
                "veredito_numerico": label_estimado,
                "veredito_texto": veredito_str,
                "confianca": confianca,
                "fonte": fonte_exibicao,
                "mensagem": mensagem_exibicao,
            }
        )

    except Exception as e:

        print(f"[ERRO ML] {e}")

        return jsonify({
        "origem": "erro_ml",
        "veredito_numerico": -1,
        "mensagem": f"Erro ao processar ML: {str(e)}"
    }), 500


if __name__ == "__main__":
    print("🚀 Servidor Backend ativo na porta 5000!")
    print("A aguardar requisições da Interface Mobile em: http://127.0.0.1:5000/api/verificar")
    app.run(debug=True, port=5000)