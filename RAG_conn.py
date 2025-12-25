import pyodbc

# ✅ Correct SQL Server connection settings
server = "DESKTOP-S0M48FL\SQLEXPRESS"  # OR "localhost"
database = "innovision"
username = "sa"  # SQL Authentication (Use your credentials)
password = "admin"
use_windows_auth = False  # Set True for Windows Authentication

# ✅ Connection String
if use_windows_auth:
    conn = pyodbc.connect(
        f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};Trusted_Connection=yes;"
    )
else:
    conn = pyodbc.connect(
        f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}"
    )

cursor = conn.cursor()

# ✅ Test Connection
cursor.execute("SELECT @@VERSION")  # Checking SQL Server version
print("✅ Connected to SQL Server Successfully!\n", cursor.fetchone())

cursor.close()
conn.close()
