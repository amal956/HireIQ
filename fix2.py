with open("app.py", "r") as f:
    content = f.read()

# Replace all closing patterns
content = content.replace('""", unsafe_allow_html=True)', '""", unsafe_allow_html=True)')
content = content.replace('\n    """, unsafe_allow_html=True)', ', unsafe_allow_html=True)')

# Now find any st.markdown blocks missing it
import re
content = re.sub(
    r'(st\.markdown\(f?""")(.*?)(""")\s*\)',
    lambda m: m.group(0) if 'unsafe_allow_html' in m.group(0)
              else m.group(1) + m.group(2) + m.group(3) + ', unsafe_allow_html=True)',
    content,
    flags=re.DOTALL
)

with open("app.py", "w") as f:
    f.write(content)
print("Done!")
