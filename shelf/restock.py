
"""Part B: turn the detections into a restock list the store team can act on."""
from __future__ import annotations


def restock(
    detections_by_image: dict[str, list[dict]],
    planogram: dict[str, dict],
) -> list[str]:
    """Create a restock list from shelf detections and the planogram."""
    restock_list = []

    # Follow the photo order in the planogram.
    for image_name, shelf_info in planogram.items():
        location = shelf_info["location"]

        # Count gaps for each shelf and section.
        for shelf in sorted(shelf_info["shelves"], key=lambda s: s["shelf"]):
            for section in sorted(
                shelf["sections"], key=lambda s: s["x1"]
            ):
                gap_count = 0

                for detection in detections_by_image.get(image_name, []):
                    # Count only gap detections with score >= 0.5.
                    if detection.get("label") != "gap":
                        continue

                    if detection.get("score", 0) < 0.5:
                        continue

                    x1, y1, x2, y2 = detection["box"]
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    # Check whether the gap belongs to this shelf.
                    if not (shelf["y1"] <= center_y < shelf["y2"]):
                        continue

                    # Check whether the gap belongs to this section.
                    if not (section["x1"] <= center_x < section["x2"]):
                        continue

                    gap_count += 1

                # Add a line only when this section has one or more gaps.
                if gap_count > 0:
                    gap_word = "gap" if gap_count == 1 else "gaps"

                    restock_list.append(
                        f"{location}, shelf {shelf['shelf']}: "
                        f"{gap_count} {gap_word}, restock {section['product']}"
                    )

    return restock_list
