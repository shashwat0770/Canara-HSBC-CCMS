import fitz # PyMuPDF
doc = fitz.open()
page = doc.new_page()
p = fitz.Point(50, 72)
page.insert_text(p, "This is a training document about Insurance policies. The lead might ask about riders and premiums.", fontsize=12)
doc.save("test_upload.pdf")
