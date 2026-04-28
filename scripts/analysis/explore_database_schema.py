"""
Explore database schema to understand all available tables and columns
for the XAI filter decomposition analysis.

Key question: What columns exist in compounds, compound_patterns,
individual_predictions, and reliable_compounds that let us independently
test filter combinations (ensemble avg, unanimous, XAI attribution)?
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import psycopg2

# Update connection details as needed
DB_CONFIG = {
    'dbname': 'antimicrobial_xai',
    'host': 'localhost',
    'port': 5432,
}

TABLES_OF_INTEREST = [
    'compounds',
    'compound_patterns',
    'individual_predictions',
    'reliable_compounds',
    'compound_fragments',
    'pathogens',
    's_aureus_model_predictions',
    's_aureus_model_attributions',
]


def explore_schema(cur):
    """List all tables and their columns."""

    print("=" * 80)
    print("DATABASE SCHEMA EXPLORATION")
    print("=" * 80)

    # 1. List all tables with row counts
    print("\n--- ALL TABLES WITH ROW COUNTS ---\n")
    cur.execute("""
        SELECT schemaname, tablename
        FROM pg_tables
        WHERE schemaname = 'public'
        ORDER BY tablename
    """)
    tables = cur.fetchall()

    for schema, table in tables:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        count = cur.fetchone()[0]
        print(f"  {table:<40} {count:>12,} rows")

    # 2. Detailed columns for key tables
    for table in TABLES_OF_INTEREST:
        print(f"\n{'=' * 80}")
        print(f"TABLE: {table}")
        print(f"{'=' * 80}")

        cur.execute("""
            SELECT column_name, data_type, is_nullable,
                   column_default
            FROM information_schema.columns
            WHERE table_name = %s AND table_schema = 'public'
            ORDER BY ordinal_position
        """, (table,))

        cols = cur.fetchall()
        if not cols:
            print("  (table not found)")
            continue

        print(f"  {'Column':<40} {'Type':<20} {'Nullable':<10}")
        print(f"  {'-'*40} {'-'*20} {'-'*10}")
        for col_name, data_type, nullable, default in cols:
            print(f"  {col_name:<40} {data_type:<20} {nullable:<10}")

        # 3. Show 3 sample rows
        print(f"\n  Sample rows (first 3):")
        cur.execute(f"SELECT * FROM {table} LIMIT 3")
        sample_rows = cur.fetchall()
        col_names = [desc[0] for desc in cur.description]

        for i, row in enumerate(sample_rows):
            print(f"\n  --- Row {i+1} ---")
            for col_name, val in zip(col_names, row):
                print(f"    {col_name:<40} = {val}")

    # 4. Check distinct values for key categorical columns
    print(f"\n{'=' * 80}")
    print("DISTINCT VALUES FOR KEY COLUMNS")
    print(f"{'=' * 80}")

    categorical_checks = [
        ('compounds', 'pathogen_id'),
        ('compounds', 'data_group'),
        ('reliable_compounds', 'reliability_level'),
        ('reliable_compounds', 'pathogen_id'),
        ('compound_patterns', 'pathogen_id'),
        ('individual_predictions', 'pathogen_id'),
        ('individual_predictions', 'model_number'),
    ]

    for table, col in categorical_checks:
        try:
            cur.execute(f"""
                SELECT {col}, COUNT(*)
                FROM {table}
                GROUP BY {col}
                ORDER BY COUNT(*) DESC
                LIMIT 20
            """)
            results = cur.fetchall()
            print(f"\n  {table}.{col}:")
            for val, count in results:
                print(f"    {str(val):<30} {count:>12,}")
        except Exception as e:
            print(f"\n  {table}.{col}: ERROR - {e}")
            cur.connection.rollback()

    # 5. Check if compound_patterns has the decomposed filter info
    print(f"\n{'=' * 80}")
    print("COMPOUND_PATTERNS — CHECKING FOR FILTER DECOMPOSITION COLUMNS")
    print(f"{'=' * 80}")

    try:
        cur.execute("""
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'compound_patterns' AND table_schema = 'public'
            ORDER BY ordinal_position
        """)
        cols = cur.fetchall()
        print("  Columns:", [c[0] for c in cols])

        # Check distinct values for likely categorical columns
        for col in cols:
            col_name = col[0]
            if any(kw in col_name.lower() for kw in ['class', 'type', 'status', 'level', 'category', 'pattern', 'correct', 'agree', 'scenario']):
                try:
                    cur.execute(f"SELECT {col_name}, COUNT(*) FROM compound_patterns GROUP BY {col_name} ORDER BY COUNT(*) DESC LIMIT 10")
                    results = cur.fetchall()
                    print(f"\n  compound_patterns.{col_name}:")
                    for val, count in results:
                        print(f"    {str(val):<30} {count:>12,}")
                except:
                    cur.connection.rollback()
    except Exception as e:
        print(f"  ERROR: {e}")
        cur.connection.rollback()


def main():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()
        explore_schema(cur)
        cur.close()
        conn.close()
    except psycopg2.OperationalError as e:
        print(f"Connection failed with config: {DB_CONFIG}")
        print(f"Error: {e}")
        print("\nPlease update DB_CONFIG with correct connection details.")


if __name__ == "__main__":
    main()
