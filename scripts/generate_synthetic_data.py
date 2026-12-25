"""Generate a synthetic demo dataset for development and tests.

This is NOT a substitute for real training data. It builds phishing and legitimate
emails by combining templates with randomised details (names, links, deadlines) so
the pipeline can be exercised end to end. For real use, train on a public corpus
such as Enron (ham) plus PhishTank or the Kaggle phishing email dataset.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

random.seed(42)

FIRST = ["Priya", "Rahul", "Sneha", "Vikram", "Anita", "Karthik", "Meera", "Arjun", "Divya", "Rohan"]
LAST = ["Sharma", "Iyer", "Patel", "Reddy", "Nair", "Gupta", "Menon", "Rao", "Das", "Joshi"]
COMPANIES = ["Acme Corp", "Infosys", "Zoho", "Freshworks", "Razorpay", "Flipkart", "Swiggy", "Zepto"]
BANKS = ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Paytm"]
DOMAINS = ["secure-verify", "account-alert", "login-update", "webmail-access", "billing-center"]
TLDS = [".zip", ".xyz", ".top", ".click", ".link", ".buzz"]

PHISH_SUBJECTS = [
    "URGENT: Your {bank} account has been suspended",
    "Action required: verify your account within 24 hours",
    "Final notice: unusual activity on your {bank} login",
    "Your parcel delivery failed - pay the fee now",
    "Congratulations!! You have won a prize",
    "Your password expires today - login to renew",
    "Invoice attached - immediate payment required",
    "Refund pending: confirm your bank details",
    "Security alert: confirm your OTP to unlock account",
    "Limited time offer - claim now!!!",
]

PHISH_BODIES = [
    "Dear customer,\n\nWe detected unusual activity on your account. To avoid suspension, verify your login credentials immediately at {url}.\n\nFailure to act within 24 hours will result in permanent lock.\n{bank} Security Team",
    "<p>Dear user,</p><p>Your account will be suspended. <a href=\"{url}\">Click here</a> to confirm your password and OTP.</p><p>Act now!</p>",
    "URGENT!!! Your {bank} account is locked. Login now at {ip_url} and enter your username, password and OTP to restore access.",
    "Hello,\n\nWe were unable to deliver your package. Pay the shipping fee of {amount} at {url} within 24 hours or the parcel will be returned.\n\nDelivery Team",
    "<div>You have won {amount} in our lottery! Claim now: <a href=\"{url}\">Claim prize</a></div>",
    "Dear valued customer,\nPlease confirm your bank details and PAN card number by replying to this email so we can process your refund of {amount}.",
    "Your invoice {inv} is attached. Immediate payment required via wire transfer or gift card. Contact us at {url}.",
    "<p>Sign in at <a href=\"{url}\">account.secure-verify{sld}.com</a> immediately. Your password expires today!!</p>",
    "ATTENTION: suspicious login attempt from a new device. Click {url} to verify your account. Failure to verify will suspend access.",
    "Dear user, this is a final notice. Update your payment information at {ip_url} to avoid account closure.",
]

HAM_SUBJECTS = [
    "Meeting notes from today's sync",
    "Project timeline update",
    "Lunch tomorrow?",
    "Weekly newsletter - product updates",
    "Your order #{inv} has been shipped",
    "Fwd: Hackathon registration details",
    "Code review request for PR #{inv}",
    "Monthly payslip available on the HR portal",
    "Team offsite agenda",
    "Re: Slides for the client demo",
    "Reminder: sprint planning at 10 AM",
    "Thanks for joining the workshop",
]

HAM_BODIES = [
    "Hi {first},\n\nSharing notes from today's sync. Key decisions: we will ship the dashboard on Friday and pick up testing next week.\n\nThanks,\n{first2}",
    "Hello team,\n\nThe updated timeline is attached. Please review and add comments before Thursday's meeting.\n\nBest,\n{first2}",
    "Hey! Want to grab lunch tomorrow around 1pm? There's a new place near the office.\n\n{first}",
    "Hi {first},\n\nHere are this week's product updates, new features and fixes. Read more on our blog at https://blog.{company}.com/updates\n\nThe {company} team",
    "Your order has been shipped and will arrive on {date}. Track it here: https://www.{company}.com/track/{inv}\n\nThanks for shopping with us.",
    "Hi,\n\nForwarding the hackathon registration details. The deadline for submissions is next Monday. Let me know if you want to team up.\n\n{first}",
    "Hi {first},\n\nCould you take a look at PR #{inv} when you get a chance? It fixes the pagination bug we discussed.\n\nThanks,\n{first2}",
    "Dear {first},\n\nYour payslip for this month is now available on the employee portal. Log in at https://hr.{company}.com with your existing credentials.\n\nHR Team",
    "Team,\n\nHere's the agenda for the offsite: introductions, roadmap review, and dinner at 7pm. See you there!\n\n{first2}",
    "Hi,\n\nAttached are the slides for the client demo. Let me know if anything needs changing.\n\nRe: earlier draft below\n> We can present the AR module first...\n\n{first2}",
    "Reminder that sprint planning starts at 10 AM tomorrow in the main meeting room. Please come prepared with your estimates.",
    "Thanks for joining the workshop! Materials are here: https://github.com/{company}/workshop. Feel free to open issues for questions.",
    "Hi {first},\n\nFollowing up on our call: the budget is approved and we can start on the mobile app next month.\n\nRegards,\n{first2}",
]


def fill(template: str) -> str:
    return template.format(
        first=random.choice(FIRST),
        first2=random.choice(FIRST) + " " + random.choice(LAST),
        company=random.choice(COMPANIES).split()[0].lower(),
        bank=random.choice(BANKS),
        date=random.choice(["Monday", "Tuesday", "March 14", "next Friday"]),
        inv=random.randint(1000, 9999),
        amount=random.choice(["Rs. 499", "Rs. 2,999", "$50", "$1,000", "Rs. 10,000"]),
        url=f"https://{random.choice(DOMAINS)}-{random.choice(COMPANIES).split()[0].lower()}{random.choice(TLDS)}/login",
        ip_url=f"http://{random.randint(11, 223)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}/verify",
        sld=random.randint(1, 99),
    )


def make_rows(n_per_class: int) -> list[dict]:
    rows = []
    for _ in range(n_per_class):
        rows.append({"subject": fill(random.choice(PHISH_SUBJECTS)), "body": fill(random.choice(PHISH_BODIES)), "label": 1})
        rows.append({"subject": fill(random.choice(HAM_SUBJECTS)), "body": fill(random.choice(HAM_BODIES)), "label": 0})
    random.shuffle(rows)
    return rows


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "data" / "sample_emails.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = make_rows(600)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["subject", "body", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
