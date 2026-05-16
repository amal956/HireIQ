with open("app.py", "r") as f:
    lines = f.readlines()

fixed = []
i = 0
while i < len(lines):
    line = lines[i]
    # Find closing line of st.markdown that has just """ or """)
    if line.strip() in ['""")', '""", unsafe_allow_html=True)']:
        if '""")' == line.strip():
            # Check if this markdown block has unsafe_allow_html anywhere
            # Look back to find the opening st.markdown
            j = i - 1
            found_markdown = False
            found_unsafe = False
            while j >= 0 and j >= i - 50:
                if 'st.markdown' in lines[j]:
                    found_markdown = True
                    break
                if 'unsafe_allow_html' in lines[j]:
                    found_unsafe = True
                    break
                j -= 1
            if found_markdown and not found_unsafe:
                line = line.replace('""")', '""", unsafe_allow_html=True)')
    fixed.append(line)
    i += 1

with open("app.py", "w") as f:
    f.writelines(fixed)

print("Fixed!")
