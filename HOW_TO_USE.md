# 📌 WHAT TO DO WITH THIS FOLDER - Step by Step

## You downloaded a folder called "emotion-detection-project"

Here's exactly what to do with it:

---

## STEP 1: Open the folder on your computer

1. **Find the downloaded folder** - It's probably in your Downloads folder
2. **Double-click** to open it
3. **You should see these files**:
   - README.md
   - START_HERE.md
   - requirements.txt
   - setup.py
   - And folders: src, frontend, tests, configs, docs

---

## STEP 2: Open a terminal/command prompt in this folder

### On Windows:
1. Open the folder in File Explorer
2. Click in the address bar at the top
3. Type `cmd` and press Enter
4. A black window (command prompt) will open

### On Mac/Linux:
1. Open the folder in Finder/File Manager
2. Right-click in the folder
3. Choose "Open Terminal Here" or "New Terminal at Folder"

**You should now see a terminal window with a prompt like:**
```
C:\Users\YourName\Downloads\emotion-detection-project>
```

---

## STEP 3: Install Python packages

Copy and paste this command into the terminal and press Enter:

```bash
pip install -r requirements.txt
```

**This will take 5-10 minutes** - It's downloading all the AI libraries needed.

Wait until you see "Successfully installed..." messages.

---

## STEP 4: Download language data

Copy and paste this command and press Enter:

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet')"
```

You should see "[nltk_data] Downloading..." messages.

---

## STEP 5: Prepare the data

Copy and paste this command and press Enter:

```bash
python src/data_preparation.py
```

**This takes 2-5 minutes** - It's creating sample emotion data.

You should see:
- "Loading emotion dataset..."
- "Loaded X samples"
- "Data saved to..."

---

## STEP 6: Train the models (THIS IS THE LONG PART)

Copy and paste this command and press Enter:

```bash
python src/model_training.py
```

**This takes 30-60 minutes on a regular computer** (10-20 minutes if you have a GPU).

You'll see:
- "Loading data..."
- "Loading roberta-base..."
- Progress bars for training
- "Training complete!"

**Go get coffee/lunch - this is normal!**

---

## STEP 7: Test if everything works

Copy and paste this command and press Enter:

```bash
python examples.py
```

If you see emotion predictions, **SUCCESS!** Everything is working!

---

## STEP 8: Start the application

You need TWO terminal windows:

### Terminal 1 - Start the API:
```bash
python src/api.py
```

You should see:
```
INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000
```

**Leave this window open!**

### Terminal 2 - Start the web interface:

Open a NEW terminal in the same folder (repeat Step 2), then:

```bash
streamlit run frontend/app.py
```

You should see:
```
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

**A browser window should open automatically!**

---

## STEP 9: Use the application

In your browser at http://localhost:8501:

1. Type any text like "I am so happy!"
2. Click "Analyze"
3. See the emotion prediction!

---

## 🎯 QUICK REFERENCE

### If something doesn't work:

**Problem**: "pip: command not found"
- **Solution**: Install Python first from python.org

**Problem**: "No module named 'torch'"
- **Solution**: Run Step 3 again: `pip install -r requirements.txt`

**Problem**: "Models not found"
- **Solution**: Complete Step 6 (training takes time!)

**Problem**: "Port already in use"
- **Solution**: Close other terminals and try again

---

## 📋 WHAT EACH FILE DOES

- **requirements.txt** - List of packages to install
- **src/data_preparation.py** - Creates training data
- **src/model_training.py** - Trains the AI models
- **src/inference.py** - Makes predictions
- **src/api.py** - The API server
- **frontend/app.py** - The web interface
- **tests/test_suite.py** - Tests the system
- **examples.py** - Example usage

---

## 🎓 FOR SUBMISSION/DEMO

### To run tests:
```bash
pytest tests/test_suite.py -v
```

### To see API documentation:
After starting the API (Step 8), open:
http://localhost:8000/docs

### To check if trained models exist:
Look in the folder - you should see:
- `models/roberta/` folder with files
- `models/distilbert/` folder with files

---

## ⏱️ TIME ESTIMATES

- Steps 1-4: **10 minutes**
- Step 5 (data prep): **5 minutes**
- Step 6 (training): **30-60 minutes** ⚠️ LONGEST STEP
- Steps 7-9: **5 minutes**

**Total: About 1 hour** (mostly waiting for training)

---

## 🆘 STILL STUCK?

1. Make sure Python is installed: `python --version`
2. Make sure you're in the right folder: `dir` (Windows) or `ls` (Mac/Linux)
3. Read the error messages - they usually tell you what's wrong
4. Try the commands one at a time, not all at once

---

## ✅ SUCCESS CHECKLIST

- [ ] Folder opened on your computer
- [ ] Terminal/command prompt opened in the folder
- [ ] Requirements installed (Step 3)
- [ ] NLTK data downloaded (Step 4)
- [ ] Data prepared (Step 5)
- [ ] Models trained (Step 6) - **Don't skip this!**
- [ ] Examples work (Step 7)
- [ ] API and frontend running (Step 8)
- [ ] Can see predictions in browser (Step 9)

---

**That's it! Follow these steps in order and you'll have a working emotion detection system!**

---

## 📱 NEED TO DEMO THIS?

Once Steps 1-9 are complete:

1. Keep the API and frontend running (Step 8)
2. Open browser to http://localhost:8501
3. Type different emotional texts
4. Show the predictions
5. Show the batch processing feature
6. Show the model comparison

**Perfect for video demonstration!**

---

**Remember: Step 6 (training) takes the longest - be patient! ⏰**
