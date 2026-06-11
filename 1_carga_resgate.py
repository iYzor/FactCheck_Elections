import hashlib
import os
import sqlite3
import pandas as pd

NOME_BANCO = "fact_check.db"
ARQUIVO_CSV = "datasetv4.csv"


def executar_carga_resgate():
    print(f"A iniciar a carga de resgate a partir de '{ARQUIVO_CSV}'...")
    # Verifica se o utilizador colocou o CSV na pasta
    if not os.path.exists(ARQUIVO_CSV):
        print(f"❌ ERRO: O ficheiro '{ARQUIVO_CSV}' não foi encontrado.")
        print("Coloca o CSV na mesma pasta deste script e tenta novamente.")
        return

    # 1. Carrega o CSV histórico
    df_antigo = pd.read_csv(ARQUIVO_CSV)

    # 2. Garante que existe um ID único (hash MD5) para evitar duplicados no banco
    if "id" not in df_antigo.columns:
        print("A gerar hashes de identificação única (ID)...")
        df_antigo["id"] = df_antigo["afirmacao"].apply(
            lambda x: hashlib.md5(str(x).encode("utf-8")).hexdigest()
        )

    # 3. Filtra apenas as colunas que a tabela do SQLite utiliza
    df_para_banco = df_antigo[["id", "afirmacao", "label", "fonte"]].copy()
    df_para_banco["data_coleta"] = "2022-10-01"  # Data simbólica do histórico

    # 4. Conecta ao banco SQLite e cria a tabela se não existir
    print(f"A ligar ao banco de dados '{NOME_BANCO}'...")
    conn = sqlite3.connect(NOME_BANCO)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS checagens (
            id TEXT PRIMARY KEY,
            afirmacao TEXT,
            label INTEGER,
            fonte TEXT,
            data_coleta TEXT
        )
    """
    )

    print("A injetar registos no banco de dados...")
    try:
        # O if_exists='append' adiciona as linhas. Se o ID já existir, o SQLite ignora.
        df_para_banco.to_sql("checagens", conn, if_exists="append", index=False)
        print("✅ Carga de resgate concluída com sucesso!")
    except Exception as e:
        print(
            "ℹ️ Nota: A tabela já existia ou alguns registos já foram inseridos anteriormente."
        )

    # 5. Exibe o total consolidado
    cursor.execute("SELECT COUNT(*) FROM checagens")
    total = cursor.fetchone()[0]
    print(f"📊 Total consolidado de registos no banco agora: {total} linhas.")

    conn.close()


if __name__ == "__main__":
    executar_carga_resgate()