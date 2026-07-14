import importlib.util
packages = [
    'flask',
    'flask_wtf',
    'wtforms',
    'dotenv',
    'bs4',
    'crewai',
]
for pkg in packages:
    spec = importlib.util.find_spec(pkg)
    print(pkg, spec is not None, spec.origin if spec else None)

try:
    import crewai
    print('crewai attrs:', [a for a in dir(crewai) if a in ('Agent','Task','Crew','Process')])
except Exception as e:
    print('crewai import error:', type(e).__name__, e)
