from flask import Flask, redirect, render_template, request

app = Flask(__name__)

@app.route('/')
def home_page():
    return render_template('home.html')


app.run(debug=True)