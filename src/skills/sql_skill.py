"""
SQL Skill

Skills for SQL database operations.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote_plus

import pandas as pd

from .base_skill import BaseSkill, SkillResult


class SQLSkill(BaseSkill):
    """
    Skill for SQL database operations.

    Operations:
    - Execute SQL queries
    - Read tables into DataFrames
    - Write DataFrames to tables
    - Get database/table metadata
    - Run parameterized queries
    """

    def __init__(self):
        super().__init__(
            name="SQL Skill",
            description="Execute SQL queries and database operations"
        )
        self._engine = None
        self._connection_string = None

    def execute(
        self,
        operation: str,
        **kwargs
    ) -> SkillResult:
        """Execute a SQL operation."""
        operations = {
            "connect": self.connect,
            "query": self.query,
            "read_table": self.read_table,
            "write_table": self.write_table,
            "list_tables": self.list_tables,
            "table_info": self.table_info,
            "execute_script": self.execute_script,
        }

        if operation not in operations:
            return SkillResult(
                success=False,
                message=f"Unknown operation: {operation}",
                error=f"Available operations: {list(operations.keys())}"
            )

        try:
            return operations[operation](**kwargs)
        except Exception as e:
            return SkillResult(
                success=False,
                message=f"Operation '{operation}' failed",
                error=str(e)
            )

    def connect(
        self,
        connection_string: Optional[str] = None,
        dialect: str = "sqlite",
        host: str = "localhost",
        port: Optional[int] = None,
        database: str = "",
        username: Optional[str] = None,
        password: Optional[str] = None
    ) -> SkillResult:
        """
        Connect to a database.

        Args:
            connection_string: Full SQLAlchemy connection string
            dialect: Database dialect (sqlite, postgresql, mysql, etc.)
            host: Database host
            port: Database port
            database: Database name
            username: Username
            password: Password

        Returns:
            SkillResult with connection status
        """
        from sqlalchemy import create_engine

        if connection_string:
            self._connection_string = connection_string
        else:
            # Build connection string
            if dialect == "sqlite":
                self._connection_string = f"sqlite:///{database}"
            else:
                port_str = f":{port}" if port else ""
                if username and password:
                    auth = f"{username}:{quote_plus(password)}@"
                else:
                    auth = ""
                self._connection_string = f"{dialect}://{auth}{host}{port_str}/{database}"

        self._engine = create_engine(self._connection_string)

        # Test connection
        with self._engine.connect() as conn:
            pass

        return SkillResult(
            success=True,
            message=f"Connected to database",
            metadata={
                "dialect": dialect,
                "database": database
            }
        )

    def query(
        self,
        sql: str,
        params: Optional[Dict[str, Any]] = None
    ) -> SkillResult:
        """
        Execute a SQL query and return results.

        Args:
            sql: SQL query string
            params: Query parameters (for parameterized queries)

        Returns:
            SkillResult with query results as DataFrame
        """
        if self._engine is None:
            return SkillResult(
                success=False,
                message="Not connected to database",
                error="Call 'connect' first"
            )

        df = pd.read_sql(sql, self._engine, params=params)

        return SkillResult(
            success=True,
            message=f"Query returned {len(df)} rows",
            data=df,
            metadata={
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def read_table(
        self,
        table_name: str,
        schema: Optional[str] = None,
        columns: Optional[List[str]] = None,
        chunksize: Optional[int] = None
    ) -> SkillResult:
        """
        Read an entire table into a DataFrame.

        Args:
            table_name: Name of the table
            schema: Database schema
            columns: Specific columns to read
            chunksize: Read in chunks

        Returns:
            SkillResult with table data
        """
        if self._engine is None:
            return SkillResult(
                success=False,
                message="Not connected to database",
                error="Call 'connect' first"
            )

        df = pd.read_sql_table(
            table_name,
            self._engine,
            schema=schema,
            columns=columns,
            chunksize=chunksize
        )

        if chunksize:
            # Return iterator info
            return SkillResult(
                success=True,
                message=f"Created iterator for table '{table_name}'",
                data=df,
                metadata={"chunksize": chunksize}
            )

        return SkillResult(
            success=True,
            message=f"Read {len(df)} rows from '{table_name}'",
            data=df,
            metadata={
                "table": table_name,
                "rows": len(df),
                "columns": len(df.columns)
            }
        )

    def write_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        schema: Optional[str] = None,
        if_exists: str = "fail",
        index: bool = False,
        dtype: Optional[Dict[str, Any]] = None
    ) -> SkillResult:
        """
        Write a DataFrame to a database table.

        Args:
            df: DataFrame to write
            table_name: Target table name
            schema: Database schema
            if_exists: 'fail', 'replace', or 'append'
            index: Write index as column
            dtype: Column type specifications

        Returns:
            SkillResult with write status
        """
        if self._engine is None:
            return SkillResult(
                success=False,
                message="Not connected to database",
                error="Call 'connect' first"
            )

        df.to_sql(
            table_name,
            self._engine,
            schema=schema,
            if_exists=if_exists,
            index=index,
            dtype=dtype
        )

        return SkillResult(
            success=True,
            message=f"Wrote {len(df)} rows to '{table_name}'",
            metadata={
                "table": table_name,
                "rows": len(df),
                "if_exists": if_exists
            }
        )

    def list_tables(
        self,
        schema: Optional[str] = None
    ) -> SkillResult:
        """
        List all tables in the database.

        Args:
            schema: Database schema

        Returns:
            SkillResult with list of tables
        """
        if self._engine is None:
            return SkillResult(
                success=False,
                message="Not connected to database",
                error="Call 'connect' first"
            )

        from sqlalchemy import inspect
        inspector = inspect(self._engine)
        tables = inspector.get_table_names(schema=schema)

        return SkillResult(
            success=True,
            message=f"Found {len(tables)} tables",
            data=tables,
            metadata={"schema": schema}
        )

    def table_info(
        self,
        table_name: str,
        schema: Optional[str] = None
    ) -> SkillResult:
        """
        Get information about a table.

        Args:
            table_name: Name of the table
            schema: Database schema

        Returns:
            SkillResult with table metadata
        """
        if self._engine is None:
            return SkillResult(
                success=False,
                message="Not connected to database",
                error="Call 'connect' first"
            )

        from sqlalchemy import inspect
        inspector = inspect(self._engine)

        columns = inspector.get_columns(table_name, schema=schema)
        pk = inspector.get_pk_constraint(table_name, schema=schema)
        fks = inspector.get_foreign_keys(table_name, schema=schema)
        indexes = inspector.get_indexes(table_name, schema=schema)

        return SkillResult(
            success=True,
            message=f"Info for table '{table_name}'",
            metadata={
                "table": table_name,
                "columns": [
                    {
                        "name": c["name"],
                        "type": str(c["type"]),
                        "nullable": c.get("nullable", True)
                    }
                    for c in columns
                ],
                "primary_key": pk,
                "foreign_keys": fks,
                "indexes": indexes
            }
        )

    def execute_script(
        self,
        sql: str
    ) -> SkillResult:
        """
        Execute a SQL script (multiple statements).

        Args:
            sql: SQL script with multiple statements

        Returns:
            SkillResult with execution status
        """
        if self._engine is None:
            return SkillResult(
                success=False,
                message="Not connected to database",
                error="Call 'connect' first"
            )

        from sqlalchemy import text

        statements = [s.strip() for s in sql.split(";") if s.strip()]

        with self._engine.connect() as conn:
            for stmt in statements:
                conn.execute(text(stmt))
            conn.commit()

        return SkillResult(
            success=True,
            message=f"Executed {len(statements)} statements",
            metadata={"statements_count": len(statements)}
        )

    def query_to_df(
        self,
        df: pd.DataFrame,
        sql: str
    ) -> SkillResult:
        """
        Execute SQL query on a DataFrame using pandasql.

        Args:
            df: DataFrame to query
            sql: SQL query (use 'df' as table name)

        Returns:
            SkillResult with query results
        """
        try:
            from pandasql import sqldf
        except ImportError:
            # Fallback using SQLite in-memory
            import sqlite3
            conn = sqlite3.connect(":memory:")
            df.to_sql("df", conn, index=False)
            result = pd.read_sql(sql, conn)
            conn.close()

            return SkillResult(
                success=True,
                message=f"Query returned {len(result)} rows",
                data=result
            )

        result = sqldf(sql, {"df": df})

        return SkillResult(
            success=True,
            message=f"Query returned {len(result)} rows",
            data=result
        )
