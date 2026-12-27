// Shows the notes from the bottom of the page in a popup next to the links

const GAP = 6; // between the link and the popup, in px

const popup = document.getElementById("popup");

function showNote(event) {
  if (!popup.showPopover) return; // old browser, the link leads to the note
  event.preventDefault();
  const link = event.currentTarget;
  popup.innerHTML = document.querySelector(link.getAttribute("href")).innerHTML;
  popup.showPopover();

  const { left, top, bottom } = link.getBoundingClientRect();
  const { offsetWidth: width, offsetHeight: height } = popup;
  const pageWidth = document.documentElement.clientWidth;
  const fitsBelow = bottom + GAP + height < window.innerHeight;
  popup.style.left = `${window.scrollX + Math.max(Math.min(left, pageWidth - width - GAP), GAP)}px`;
  popup.style.top = `${window.scrollY + (fitsBelow ? bottom + GAP : top - GAP - height)}px`;
}

for (const link of document.querySelectorAll(".note-link")) link.addEventListener("click", showNote);
