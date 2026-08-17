import os
import sqlite3
import pandas as pd

def create_directories():
    os.makedirs("backend/data", exist_ok=True)
    os.makedirs("backend/data/hr_policies", exist_ok=True)
    print("Created data directories.")

def setup_sqlite_database():
    db_path = "backend/data/tickets.db"
    
    # Remove existing db to re-initialize fresh
    if os.path.exists(db_path):
        os.remove(db_path)
        
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tickets table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_id VARCHAR(10) PRIMARY KEY,
        title TEXT,
        description TEXT,
        priority VARCHAR(10),
        status VARCHAR(15),
        department VARCHAR(20),
        assignee VARCHAR(30),
        created_date VARCHAR(10)
    )
    """)
    
    tickets_data = [
        ("IT-101", "VPN Access Issues", "Employee cannot connect to the corporate VPN from home. Getting error code 403.", "High", "Pending", "HR", "Sarah Jenkins", "2026-08-10"),
        ("IT-102", "Laptop Battery Replacement", "Battery draining completely in 30 minutes. Needs hardware replacement.", "Medium", "In Progress", "Sales", "David Miller", "2026-08-11"),
        ("IT-103", "Software License Activation", "Need license key for Adobe Creative Suite for design tasks.", "Low", "Resolved", "Marketing", "Sarah Jenkins", "2026-08-09"),
        ("IT-104", "Network Latency in Office", "HR department experiencing frequent network drops and high latency during video calls.", "High", "Pending", "HR", "Alex Rivera", "2026-08-12"),
        ("IT-105", "Database Access Request", "Developer requesting read-access to the customer staging SQL database.", "Medium", "Pending", "Engineering", "Alex Rivera", "2026-08-13"),
        ("IT-106", "Monitor Flashing/Blinking", "External 4K monitor keeps blinking off and on when connected via USB-C.", "Low", "Pending", "Engineering", "David Miller", "2026-08-14"),
        ("IT-107", "Payroll System Access Failure", "Finance lead unable to log into ADP payroll dashboard. Token expired.", "Critical", "In Progress", "Finance", "Alex Rivera", "2026-08-15"),
        ("IT-108", "Email Sync Error on Mobile", "Outlook mobile client not syncing corporate emails on iOS device.", "Medium", "Resolved", "Operations", "David Miller", "2026-08-08")
    ]
    
    cursor.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)", tickets_data)
    conn.commit()
    conn.close()
    print("Created and populated SQLite database: tickets.db")

def setup_csv_data():
    csv_path = "backend/data/ops_data.csv"
    
    ops_data = {
        "product_id": ["PROD-001", "PROD-002", "PROD-003", "PROD-004", "PROD-005", "PROD-006", "PROD-007", "PROD-008"],
        "product_name": ["Ergonomic Desk Chair", "4K USB-C Monitor", "Mechanical Keyboard", "Noise-Cancelling Headphones", "Standing Desk", "USB-C Multi-Port Hub", "HD Webcam 1080p", "Wireless Ergonomic Mouse"],
        "category": ["Furniture", "Electronics", "Accessories", "Electronics", "Furniture", "Accessories", "Electronics", "Accessories"],
        "stock_level": [45, 12, 120, 85, 19, 250, 60, 145],
        "pending_shipments": [5, 15, 0, 8, 2, 45, 10, 12],
        "warehouse_location": ["Building A - Row 4", "Building B - Row 2", "Building A - Row 1", "Building C - Row 5", "Building A - Row 5", "Building C - Row 2", "Building B - Row 1", "Building A - Row 2"],
        "supplier": ["OfficeComfort Ltd", "ElectroTech Corp", "KeyClick Systems", "AudioFlow Inc", "OfficeComfort Ltd", "LinkGear Co", "VisionStream", "KeyClick Systems"],
        "last_updated": ["2026-08-01", "2026-08-05", "2026-07-28", "2026-08-12", "2026-08-03", "2026-08-14", "2026-08-11", "2026-08-07"]
    }
    
    df = pd.DataFrame(ops_data)
    df.to_csv(csv_path, index=False)
    print("Created and populated CSV: ops_data.csv")

def setup_hr_policies():
    # HR Policy 1: Remote Work Policy
    remote_work = """# HR Policy 402: Remote and Hybrid Work Guidelines
Last Updated: 2026-08-01
Category: HR Policies
Version: 3.2

## 1. Overview and Eligibility
The organization supports flexible working conditions to enhance work-life balance and operational efficiency. All full-time employees who have completed their 90-day probationary period are eligible to request hybrid or full-remote arrangements, subject to departmental approval.

## 2. Remote Work Models
- Hybrid Model: Employees work a minimum of 2 days per week from the corporate office. The remaining 3 days can be worked remotely.
- Full-Remote Model: Employees work 100% remotely. This requires VP-level approval and a documented business justification.

## 3. Home Office Equipment Allowance
Eligible hybrid and remote employees are entitled to a one-time Home Office Equipment Stipend of $500. This stipend can be used to purchase ergonomic chairs, standing desks, external keyboards, and mice.
Additionally, the IT department provides standard equipment which does not count towards the $500 stipend:
- One corporate standard laptop (replaces desk-based desktop)
- Up to two 24-inch external monitors
- USB-C Multi-port adapter and docking station
- Standard keyboard and wireless mouse

All IT-provided equipment remains company property and must be returned upon termination of employment.

## 4. Internet and Utilities Reimbursement
Full-remote employees are eligible for a monthly internet subsidy of $50 to ensure reliable high-speed broadband connections. Hybrid employees are not eligible for monthly recurring utility subsidies. All remote workers must maintain an internet connection speed of at least 50 Mbps download and 10 Mbps upload to ensure quality of service for VoIP and video calls.

## 5. Security and Data Protection
Employees working remotely must adhere to the Information Security Policy.
- Never work on public, unsecured Wi-Fi networks without activating the corporate VPN.
- Keep corporate laptops locked when away from the workspace.
- Do not allow family members or non-employees to use company-issued hardware.
- Store all business documents on secure cloud servers (Google Drive / OneDrive) rather than local storage.
"""

    # HR Policy 2: Benefits and PTO Policy
    benefits = """# HR Policy 305: Employee Benefits, Health, and Paid Time Off
Last Updated: 2026-06-15
Category: HR Policies
Version: 4.1

## 1. Health and Wellness Coverage
The company offers comprehensive health, dental, and vision insurance to all full-time employees starting on their first day of employment. Premium subsidies cover 80% for individual employees and 60% for family dependents. 
Additionally, employees have access to a Health Savings Account (HSA) with a company matching contribution of up to $1,000 annually.

## 2. Paid Time Off (PTO) Allocation
Full-time employees receive PTO based on their tenure:
- 0 to 2 years: 15 days of PTO per calendar year.
- 2 to 5 years: 20 days of PTO per calendar year.
- 5+ years: 25 days of PTO per calendar year.

A maximum of 5 unused PTO days can be rolled over to the next calendar year. Any additional unused PTO above the 5-day limit will expire on December 31st.

## 3. Sick Leave and Wellness Days
Employees receive 10 paid sick days per year, which are separate from PTO. Sick leave is intended for personal illness, medical appointments, or caring for immediate family members.
In addition, the company provides 2 annual "Wellness Days" meant for mental health and rejuvenation. These must be scheduled in advance with manager approval.

## 4. Continuing Education and Learning Stipend
To support professional development, the company provides a $2,000 annual Learning and Development Stipend. This can be used for conferences, professional certifications, online courses (e.g., Coursera, Udemy), or technical textbooks. Purchases must be pre-approved by the department manager and submitted via the Expense Reimbursement Portal.
"""

    # HR Policy 3: Travel and Expense Reimbursement Policy
    travel = """# HR Policy 510: Business Travel and Expense Reimbursement
Last Updated: 2026-05-10
Category: Finance & HR Policies
Version: 2.0

## 1. Policy Purpose
This policy details the guidelines and procedures for employees traveling on official company business and seeking reimbursement for incurred expenses. The core principle is that employees should travel comfortably but cost-effectively.

## 2. Travel Booking and Approvals
All domestic business travel must be approved by the department manager at least 14 days in advance. International travel requires VP-level approval at least 30 days in advance.
All flights, hotels, and car rentals must be booked through the company's designated travel portal (TripActions).
- Flights: Economy class is standard for all flights under 6 hours. Business class is permitted only for flights exceeding 6 hours with VP approval.
- Lodging: Hotel rates should not exceed $250 per night in major metropolitan areas, or $180 per night elsewhere.

## 3. Meals and Incidentals (Per Diem)
The company reimburses actual meal expenses up to a maximum daily limit (Per Diem cap) of $75 per day.
- Breakfast: Up to $15
- Lunch: Up to $20
- Dinner: Up to $40

Alcoholic beverages are not eligible for reimbursement unless purchased during client-entertainment dinners, which require prior approval and must follow client expense limits.

## 4. Ground Transportation
- Ride-sharing (Uber, Lyft) and public transit are preferred. Receipts must be uploaded for any fare exceeding $10.
- Personal Vehicle Mileage: If an employee drives their own vehicle for business purposes, they will be reimbursed at the standard IRS mileage rate (currently $0.67 per mile). Gas receipts are not reimbursable when using the mileage rate.
"""

    with open("backend/data/hr_policies/remote_work_policy.txt", "w", encoding="utf-8") as f:
        f.write(remote_work)
    with open("backend/data/hr_policies/benefits_policy.txt", "w", encoding="utf-8") as f:
        f.write(benefits)
    with open("backend/data/hr_policies/travel_policy.txt", "w", encoding="utf-8") as f:
        f.write(travel)

    print("Created HR policy text documents.")

if __name__ == "__main__":
    create_directories()
    setup_sqlite_database()
    setup_csv_data()
    setup_hr_policies()
    print("Bootstrap completed successfully.")
