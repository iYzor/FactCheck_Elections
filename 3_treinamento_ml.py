import os
import pickle
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

NOME_BANCO = "fact_check.db"
CAMINHO_MODELO = "modelo_factcheck.pkl"


def treinar_modelo():
    print("A carregar dados do banco de dados local para treinar a IA...")

    if not os.path.exists(NOME_BANCO):
        print(f"❌ ERRO: O banco de dados '{NOME_BANCO}' não foi encontrado.")
        print(
            "Executa primeiro o script '1_carga_resgate.py' para popular o banco."
        )
        return

    conn = sqlite3.connect(NOME_BANCO)
    df_ml = pd.read_sql_query("SELECT afirmacao, label FROM checagens", conn)
    conn.close()

    if len(df_ml) < 10:
        print(
            "⚠️ ATENÇÃO: Existem poucos dados no banco para treinar com qualidade."
        )
        return

    # 1. Balanceamento dos dados
    print("A balancear o dataset (pesos iguais para Falso e Verdadeiro)...")
    df_true = df_ml[df_ml["label"] == 1]
    df_false = df_ml[df_ml["label"] == 0]

    min_size = min(len(df_true), len(df_false))

    if min_size == 0:
        print("❌ ERRO: Uma das classes (0 ou 1) está vazia no banco.")
        return

    df_balanced = (
        pd.concat(
            [
                df_true.sample(min_size, random_state=42),
                df_false.sample(min_size, random_state=42),
            ]
        )
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    print(
        f"Dataset balanceado com {len(df_balanced)} linhas ({min_size} Verdadeiros / {min_size} Falsos)."
    )

    # 2. Separação de Treino e Teste
    X = df_balanced["afirmacao"]
    y = df_balanced["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Criação do Pipeline de NLP
    print("A treinar o modelo (TfidfVectorizer + LogisticRegression)...")
    # Aumentar o min_df para ignorar termos muito raros que podem causar overfitting
    # Usar stop_words em português para focar no conteúdo real
    stopwords_pt = [
        "que", "o", "a", "e", "do", "da", "de", "em", "um", "uma", "para", "é", "com", "não", "os", "as", "dos", "das", "no", "na", "por", "como", "se", "foi", "ao", "mais", "tem", "sobre", "diz"
    ]
    
    # Usar max_df para ignorar palavras que aparecem em quase todos os documentos (viés)
    # E min_df para ignorar termos muito raros
    modelo = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), 
            min_df=3, 
            max_df=0.7,
            stop_words=stopwords_pt
        ), 
        LogisticRegression(class_weight='balanced', C=0.5) # C menor para mais regularização
    )

    modelo.fit(X_train, y_train)

    # 4. Avaliação do Modelo
    y_pred = modelo.predict(X_test)

    print("\n=======================================================")
    print("MÉTRICAS DE AVALIAÇÃO DO MODELO:")
    print("=======================================================")
    print(f"Acurácia Geral: {accuracy_score(y_test, y_pred):.2f}\n")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Falso/Enganoso (0)", "Verdadeiro (1)"],
        )
    )

    # 5. Guardar o modelo em disco
    with open(CAMINHO_MODELO, "wb") as f:
        pickle.dump(modelo, f)

    print(f"✅ Modelo guardado com sucesso no ficheiro: '{CAMINHO_MODELO}'!")


if __name__ == "__main__":
    treinar_modelo()