from collections import Counter
from datetime import datetime, timedelta
import hashlib
import os
import re
import sqlite3
import time

from dotenv import load_dotenv
import pandas as pd
import requests

# Carrega as variáveis de segurança do ficheiro .env
load_dotenv()

GOOGLE_FACT_CHECK_KEY = os.getenv("GOOGLE_FACT_CHECK_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")
NOME_BANCO = "fact_check.db"


def gerar_id_unico(texto):
    return hashlib.md5(texto.encode("utf-8")).hexdigest()


def mapear_veredito(texto_veredito):
    texto = str(texto_veredito).lower()
    termos_verdadeiros = [
        "verdadeiro",
        "fato",
        "fiel",
        "preciso",
        "true",
        "correct",
        "verídico",
        "procede",
    ]
    termos_falsos = [
        "falso",
        "fake",
        "false",
        "mentira",
        "enganoso",
        "distorcido",
        "descontextualizado",
        "insustentável",
        "improcedente",
    ]

    if any(t in texto for t in termos_verdadeiros):
        return 1
    if any(t in texto for t in termos_falsos):
        return 0
    return -1


def limpar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r"http\S+", "", texto)
    texto = re.sub(r"[^a-zà-ú\s]", "", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def salvar_no_banco(df, nome_banco=NOME_BANCO):
    conn = sqlite3.connect(nome_banco)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS checagens (
            id TEXT PRIMARY KEY, afirmacao TEXT, label INTEGER, fonte TEXT, data_coleta TEXT
        )
    """
    )
    dados = df.to_records(index=False).tolist()
    cursor.executemany(
        """
        INSERT OR IGNORE INTO checagens (id, afirmacao, label, fonte, data_coleta)
        VALUES (?, ?, ?, ?, ?)
    """,
        dados,
    )
    conn.commit()
    total_novos = conn.total_changes
    conn.close()
    return total_novos


def extrair_novos_termos(df_novos, banco=NOME_BANCO):
    """Extrai novas palavras-chave e cruza com termos-âncora."""
    if df_novos.empty:
        return

    textos_fakes = " ".join(
        df_novos[df_novos["label"] == 0]["afirmacao"].astype(str).tolist()
    )
    if not textos_fakes.strip():
        return

    stopwords = {
        "que",
        "o",
        "a",
        "e",
        "do",
        "da",
        "de",
        "em",
        "um",
        "uma",
        "para",
        "é",
        "com",
        "não",
        "os",
        "as",
        "dos",
        "das",
        "no",
        "na",
        "por",
        "como",
        "se",
        "foi",
        "ao",
        "mais",
        "tem",
        "sobre",
        "diz",
        "vídeo",
        "foto",
        "mostra",
        "bolsonaro",
        "lula",
        "tse",
        "urna",
        "eleições",
        "brasil",
    }

    palavras = re.findall(r"\b[a-zà-ú]{4,}\b", textos_fakes.lower())
    palavras_uteis = [p for p in palavras if p not in stopwords]
    top_palavras = [item[0] for item in Counter(palavras_uteis).most_common(2)]

    if not top_palavras:
        return

    termos_ancora = ["urna", "fraude", "lula", "bolsonaro", "tse"]

    conn = sqlite3.connect(banco)
    cursor = conn.cursor()
    cursor.execute(
        "CREATE TABLE IF NOT EXISTS termos_dinamicos (termo TEXT PRIMARY KEY, data_descoberta TEXT)"
    )

    for palavra in top_palavras:
        for ancora in termos_ancora:
            novo_termo = f"{palavra} {ancora}"
            cursor.execute(
                "INSERT OR IGNORE INTO termos_dinamicos VALUES (?, ?)",
                (novo_termo, datetime.now().strftime("%Y-%m-%d")),
            )

    conn.commit()
    print(f"🧠 [IA Dinâmica]: Novos termos cruzados gerados a partir de: {top_palavras}")
    conn.close()


def coletar_fact_checks(keywords, ids_existentes):
    base_url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
    results = []
    for query in keywords:
        params = {
            "query": query,
            "key": GOOGLE_FACT_CHECK_KEY,
            "languageCode": "pt-BR",
            "maxAgeDays": 5,
            "pageSize": 50,
        }
        try:
            # Adicionado timeout de 10 segundos para evitar travamentos
            response = requests.get(base_url, params=params, timeout=10)
            if response.status_code == 200:
                claims = response.json().get("claims", [])
                for c in claims:
                    reviews = c.get("claimReview", [])
                    if not reviews:
                        continue
                    label = mapear_veredito(reviews[0].get("textualRating", ""))
                    if label != -1:
                        afirmacao = limpar_texto(c.get("text", ""))
                        id_afirmacao = gerar_id_unico(afirmacao)
                        if (
                            len(afirmacao.split()) > 3
                            and id_afirmacao not in ids_existentes
                        ):
                            results.append(
                                {
                                    "id": id_afirmacao,
                                    "afirmacao": afirmacao,
                                    "label": label,
                                    "fonte": reviews[0]
                                    .get("publisher", {})
                                    .get("name", ""),
                                    "data_coleta": datetime.now().strftime("%Y-%m-%d"),
                                }
                            )
                            ids_existentes.add(id_afirmacao)
        except Exception as e:
            print(f"Erro Fact-Check ({query}): {e}")
        time.sleep(1)
    return results


def coletar_noticias(keywords, ids_existentes):
    base_url = "https://newsapi.org/v2/everything"
    results = []
    ontem = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")
    for query in keywords:
        params = {
            "q": query,
            "apiKey": NEWS_API_KEY,
            "language": "pt",
            "domains": "g1.globo.com,estadao.com.br,folha.uol.com.br,tse.jus.br",
            "from": ontem,
            "pageSize": 30,
            "sortBy": "publishedAt",
        }
        try:
            # Adicionado timeout de 10 segundos para evitar travamentos
            response = requests.get(base_url, params=params, timeout=10)
            articles = response.json().get("articles", [])
            for art in articles:
                titulo = re.sub(r"[.!?]+$", "", str(art.get("title", "")).strip())
                if len(titulo.split()) >= 4:
                    afirmacao = limpar_texto(titulo)
                    id_afirmacao = gerar_id_unico(afirmacao)
                    if id_afirmacao not in ids_existentes:
                        results.append(
                            {
                                "id": id_afirmacao,
                                "afirmacao": afirmacao,
                                "label": 1,
                                "fonte": art.get("source", {}).get("name", ""),
                                "data_coleta": datetime.now().strftime("%Y-%m-%d"),
                            }
                        )
                        ids_existentes.add(id_afirmacao)
        except Exception as e:
            print(f"Erro News API ({query}): {e}")
        time.sleep(1)
    return results


if __name__ == "__main__":
    print("A iniciar a rotina diária de recolha (ETL)...")

    if not GOOGLE_FACT_CHECK_KEY or not NEWS_API_KEY:
        print("❌ ERRO: Chaves de API não encontradas. Verifica o ficheiro .env!")
        exit()

    conn = sqlite3.connect(NOME_BANCO)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS checagens (
            id TEXT PRIMARY KEY, afirmacao TEXT, label INTEGER, fonte TEXT, data_coleta TEXT
        )
    """
    )
    cursor.execute("SELECT id FROM checagens")
    ids_existentes = set(row[0] for row in cursor.fetchall())

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS termos_dinamicos (
            termo TEXT PRIMARY KEY, data_descoberta TEXT
        )
    """
    )
    cursor.execute("SELECT termo FROM termos_dinamicos")
    termos_aprendidos = [row[0] for row in cursor.fetchall()]
    conn.close()

    termos_fixos = [
        "eleições Brasil",
        "urna eletrônica",
        "TSE",
        "fraude eleitoral",
        "STF",
    ]
    # Limitar a busca a no máximo 15 termos para evitar travamentos/lentidão
    termos_busca = (termos_fixos + termos_aprendidos)[:15]

    print(f"Base consultada. Registos atuais: {len(ids_existentes)}.")
    print(
        f"A pesquisar com {len(termos_busca)} termos ({len(termos_aprendidos)} dinâmicos)..."
    )

    novos_facts = coletar_fact_checks(termos_busca, ids_existentes)
    novos_news = coletar_noticias(termos_busca, ids_existentes)
    novas_linhas = novos_facts + novos_news

    if novas_linhas:
        df_novos = pd.DataFrame(novas_linhas)
        linhas_inseridas = salvar_no_banco(df_novos)
        print(f"\nSUCESSO! {linhas_inseridas} novos registos gravados no SQLite local.")
        extrair_novos_termos(df_novos)
    else:
        print("\nNenhum dado novo encontrado hoje.")