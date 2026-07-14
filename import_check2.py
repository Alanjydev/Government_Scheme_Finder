try:
    from flask import Flask, render_template, request, redirect, url_for, flash, session, send_file
    print('flask import OK')
except Exception as e:
    print('flask import error:', type(e).__name__, e)

try:
    from flask_wtf import FlaskForm
    print('flask_wtf import OK')
except Exception as e:
    print('flask_wtf import error:', type(e).__name__, e)

try:
    from wtforms import StringField, SubmitField, SelectField
    print('wtforms import OK')
except Exception as e:
    print('wtforms import error:', type(e).__name__, e)

try:
    from wtforms.validators import DataRequired
    print('DataRequired import OK')
except Exception as e:
    print('DataRequired import error:', type(e).__name__, e)

try:
    import requests
    print('requests import OK')
except Exception as e:
    print('requests import error:', type(e).__name__, e)

try:
    from dotenv import load_dotenv
    print('dotenv import OK')
except Exception as e:
    print('dotenv import error:', type(e).__name__, e)

try:
    import bs4
    print('bs4 import OK')
except Exception as e:
    print('bs4 import error:', type(e).__name__, e)

try:
    import urllib3
    print('urllib3 import OK')
except Exception as e:
    print('urllib3 import error:', type(e).__name__, e)

try:
    from crewai import Agent, Task, Crew, Process
    print('crewai core import OK')
except Exception as e:
    print('crewai core import error:', type(e).__name__, e)

try:
    from crewai.tools import BaseTool
    print('BaseTool import OK')
except Exception as e:
    print('BaseTool import error:', type(e).__name__, e)
