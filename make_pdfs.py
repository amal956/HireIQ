from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

os.makedirs("test_resumes", exist_ok=True)

resumes = {
    "John_Matthews.pdf": """John Matthews
Email: john.matthews@gmail.com
Phone: +1-555-234-5678
LinkedIn: linkedin.com/in/johnmatthews
GitHub: github.com/johnmatthews

Summary:
Senior Data Scientist with 5 years of experience building machine learning
models and deploying AI solutions at scale.

Skills:
Python, TensorFlow, PyTorch, Scikit-learn, SQL, AWS, Docker,
Kubernetes, Pandas, NumPy, NLP, Deep Learning, Machine Learning,
Spark, Tableau, Git, Flask, REST API

Experience:
Senior Data Scientist - TechCorp AI (2021-Present)
- Improved model accuracy by 35% using ensemble methods
- Built ML pipelines serving 2 million users daily
- Reduced processing time by 60% using Apache Spark
- Led team of 5 data scientists

Education:
Master of Science in Computer Science - Stanford University 2020

Certifications:
AWS Certified Machine Learning Specialist
TensorFlow Developer Certificate""",

    "Riya_Sharma.pdf": """Riya Sharma
Email: riya.sharma@gmail.com
Phone: +91-9876543210
LinkedIn: linkedin.com/in/riyasharma

Summary:
Python developer with 3 years of experience in backend development
and data analysis.

Skills:
Python, Django, Flask, SQL, PostgreSQL, Git, HTML, CSS, REST API

Experience:
Backend Developer - Infosys (2021-2024)
- Developed REST APIs for mobile applications
- Worked with PostgreSQL databases
- Collaborated with frontend team on 5 projects

Education:
Bachelor of Technology in Computer Science - Anna University 2021""",

    "Michael_Chen.pdf": """Michael Chen
Email: michael.chen@outlook.com
Phone: +1-647-555-9821
LinkedIn: linkedin.com/in/michaelchen
GitHub: github.com/michaelchen

Summary:
Senior DevOps Engineer with 7 years of experience building
and maintaining cloud infrastructure at scale.

Skills:
AWS, Azure, GCP, Docker, Kubernetes, Terraform, Jenkins,
Ansible, Linux, Bash, Python, Git, CI/CD, Prometheus,
Grafana, Redis, PostgreSQL, GitHub Actions

Experience:
Senior DevOps Engineer - Amazon (2020-Present)
- Reduced deployment time by 70% using GitOps
- Managed Kubernetes clusters serving 50 million requests daily
- Cut infrastructure costs by 800000 dollars annually
- Led migration of 200 microservices to cloud native

Education:
Master of Science in Cloud Computing - University of Toronto 2017

Certifications:
AWS Certified Solutions Architect Professional
Certified Kubernetes Administrator""",

    "Sarah_Johnson.pdf": """Sarah Johnson
Email: sarah.johnson@gmail.com
Phone: +1-555-789-4321
LinkedIn: linkedin.com/in/sarahjohnson
GitHub: github.com/sarahjohnson

Summary:
Machine Learning Engineer with 4 years of experience
building NLP and computer vision models.

Skills:
Python, TensorFlow, PyTorch, Scikit-learn, NLP, Computer Vision,
Docker, AWS, SQL, Pandas, NumPy, Git, Flask, Keras,
Deep Learning, Machine Learning, Transformers, BERT

Experience:
Machine Learning Engineer - Google (2020-Present)
- Built NLP pipeline processing 10 million documents daily
- Improved model accuracy by 42% using transformers
- Deployed 5 ML models on AWS using Docker
- Led team of 4 engineers

Education:
Master of Science in Artificial Intelligence - MIT 2020

Certifications:
AWS Certified Machine Learning Specialist
TensorFlow Developer Certificate""",

    "David_Kumar.pdf": """David Kumar
Email: david.kumar@yahoo.com
Phone: +91-8765432109
LinkedIn: linkedin.com/in/davidkumar

Summary:
Frontend developer with 3 years of experience building
web applications using React and JavaScript.

Skills:
React, JavaScript, TypeScript, HTML, CSS, Node.js,
MongoDB, Git, REST API, Figma, Bootstrap, Vue.js

Experience:
Frontend Developer - Wipro (2021-Present)
- Built 15 responsive web applications using React
- Improved page load speed by 40%
- Integrated 20 REST APIs into frontend applications

Education:
Bachelor of Technology in Information Technology - VIT 2021""",

    "Alex_Brown.pdf": """Alex Brown
Phone: 9988776655

I am a fresher looking for job in IT sector.
I know some programming and want to learn more.

Skills:
Java, HTML

Education:
Diploma in Computer Applications 2022""",

    "Priya_Nair.pdf": """Priya Nair
Email: priya.nair@gmail.com
Phone: +91-9876541230

Summary:
Creative graphic designer with 2 years of experience
in visual design and branding.

Skills:
Photoshop, Illustrator, Figma, Canva, InDesign,
Color Theory, Typography, Logo Design

Experience:
Graphic Designer - Creative Studio (2022-Present)
- Designed 50 logos and brand identities
- Created social media content for 20 brands

Education:
Bachelor of Fine Arts - Delhi University 2022""",

    "Emma_Wilson.pdf": """Emma Wilson
Email: emma.wilson@gmail.com
Phone: +1-555-321-6789
LinkedIn: linkedin.com/in/emmawilson
GitHub: github.com/emmawilson

Summary:
Full Stack Developer with 4 years of experience building
scalable web applications and REST APIs.

Skills:
React, Node.js, Python, Django, PostgreSQL, MongoDB,
Docker, AWS, Git, TypeScript, JavaScript, GraphQL,
Redis, CI/CD, REST API, HTML, CSS

Experience:
Full Stack Developer - Microsoft (2020-Present)
- Built 3 full stack applications serving 500000 users
- Reduced API response time by 50% through optimization
- Implemented CI/CD pipelines reducing deployment time by 80%
- Mentored 3 junior developers

Education:
Bachelor of Science in Computer Science - UCLA 2020

Certifications:
AWS Certified Developer Associate""",
}

def create_pdf(filename, content):
    filepath = os.path.join("test_resumes", filename)
    c = canvas.Canvas(filepath, pagesize=letter)
    width, height = letter
    y = height - 50
    for line in content.strip().split('\n'):
        if y < 50:
            c.showPage()
            y = height - 50
        c.setFont("Helvetica", 10)
        c.drawString(50, y, line.strip())
        y -= 15
    c.save()
    print(f"✓ Created: {filename}")

for filename, content in resumes.items():
    create_pdf(filename, content)

print(f"\n✅ All {len(resumes)} PDFs created in test_resumes/ folder!")