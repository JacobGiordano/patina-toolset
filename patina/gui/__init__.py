"""patina gui: a page in the browser that shows a recipe's material while it is being written, and lets its values be changed by hand.

- settings.py  what in a recipe can be changed with a slider or a colour field, and writing the change into its text
- history.py   every version of a recipe that was shown, on disk beside it
- session.py   watches the recipe, renders it, keeps what the page shows
- server.py    the page and its data, for this computer only
- web/         the page: plain HTML, CSS and JavaScript, nothing to build and nothing loaded from elsewhere
"""
