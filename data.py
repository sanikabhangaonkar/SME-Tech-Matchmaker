import numpy as np

# Feature order:
# [Cost, Ease, Customer, Operations, Automation, Scalability, Analytics, Communication, Design, Infrastructure]

software_names = [

    "Slack",
    "WordPress",
    "Jira",
    "Zoho CRM",
    "Salesforce",
    "Power BI",
    "Notion",
    "Figma",
    "AWS",
    "QuickBooks"

]


software_matrix = np.array([

    [7, 10, 2, 2, 5, 8, 3, 10, 2, 3],  # Slack
    [9, 7, 8, 5, 5, 9, 6, 3, 7, 4],    # WordPress
    [6, 6, 3, 10, 9, 8, 6, 4, 3, 6],   # Jira
    [9, 9, 10, 5, 7, 7, 6, 5, 3, 4],   # Zoho CRM
    [3, 5, 10, 6, 9, 10, 8, 5, 3, 6],  # Salesforce
    [7, 6, 2, 4, 7, 8, 10, 2, 3, 7],   # Power BI
    [9, 10, 5, 7, 6, 7, 6, 7, 6, 3],   # Notion
    [8, 9, 3, 3, 5, 7, 5, 6, 10, 3],   # Figma
    [4, 4, 2, 7, 8, 10, 7, 2, 2, 10],  # AWS
    [7, 8, 2, 8, 10, 7, 8, 3, 2, 5]    # QuickBooks

])
