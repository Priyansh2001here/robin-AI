
import sqlite3
import json
from typing import Dict
import uuid

class SQLiteKVStore:

    def __init__(self, db_path: str = "robin_cache.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)

        with open('sql_init/01.sql', 'r') as f:
            sql_script = f.read()
        
        with self.conn:
            self.conn.executescript(sql_script)



    def add_processed_paper(self, paper_name: str):
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO processed_papers (paper_name) VALUES (?)",
                (paper_name,)
            )

    def is_paper_processed(self, paper_name: str) -> bool:
        cursor = self.conn.cursor()
        cursor.execute("SELECT 1 FROM processed_papers WHERE paper_name = ?", (paper_name,))
        return cursor.fetchone() is not None

    def store_tables(self, table_dict: Dict[uuid.UUID, Dict[str, str]]):

        if not table_dict:
            return
        
        with self.conn:
            for table_id, data in table_dict.items():
                self.conn.execute(
                    "INSERT OR REPLACE INTO tables (table_id, content, caption) VALUES (?, ?, ?)",
                    (str(table_id.hex), data.get('content', ''), data.get('caption', ''))
                )
        

    def get_table(self, table_id: str) -> Dict[str, str] | None:
        cursor = self.conn.cursor()
        cursor.execute("SELECT content, caption FROM tables WHERE table_id = ?", (table_id,))
        result = cursor.fetchone()
        return {"content": result[0], "caption": result[1]} if result else None

    def close(self):
        if self.conn:
            self.conn.close()
            print("SQLite connection closed.")
