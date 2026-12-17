from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class StudentMappingEntry:
    folder_name: str
    student_name: str
    student_id: str
    email: str
    aliases: tuple = ()

    @property
    def is_placeholder_email(self) -> bool:
        return self.email.lower().endswith("@example.com")


STUDENT_DATASET_MAPPING: List[StudentMappingEntry] = [
    StudentMappingEntry("student 1", "Arjun Kumar", "2005", "arjun2005@example.com"),
    StudentMappingEntry("student 2", "Priya Sharma", "2006", "priya2006@example.com"),
    StudentMappingEntry("student 3", "Rahul Varma", "2007", "rahul2007@example.com"),
    StudentMappingEntry("student 4", "Sneha Reddy", "2008", "sneha2008@example.com"),
    StudentMappingEntry("student 5", "Kiran Kumar", "2009", "kiran2009@example.com"),
    StudentMappingEntry("student 6", "m.gopi", "2001", "gopi@gmail.com"),
    StudentMappingEntry("student 7", "s.gopi", "2000", "sgopi@gmail.com"),
    StudentMappingEntry("student 8", "ravi", "2002", "ravi@gmail.com"),
    StudentMappingEntry("student 9", "Naveen Rao", "2010", "naveen2010@example.com", aliases=("studnet 9",)),
    StudentMappingEntry("student 10", "Divya Sri", "2011", "divya2011@example.com"),
    StudentMappingEntry("student 11", "Sai Teja", "2012", "saiteja2012@example.com"),
    StudentMappingEntry("student 12", "Pavan Kumar", "2013", "pavan2013@example.com"),
    StudentMappingEntry("student 13", "Harika", "2014", "harika2014@example.com"),
    StudentMappingEntry("student 14", "anji", "2004", "anji@gmail.com"),
]


def build_folder_lookup() -> Dict[str, StudentMappingEntry]:
    """Return case-insensitive lookup including known typo aliases such as 'studnet 9'."""
    lookup: Dict[str, StudentMappingEntry] = {}
    for entry in STUDENT_DATASET_MAPPING:
        lookup[entry.folder_name.strip().lower()] = entry
        for alias in entry.aliases:
            lookup[alias.strip().lower()] = entry
    return lookup


FOLDER_LOOKUP: Dict[str, StudentMappingEntry] = build_folder_lookup()


def resolve_student_mapping(folder_name: str) -> StudentMappingEntry | None:
    """Resolve a dataset directory name to its mapped student entry."""
    return FOLDER_LOOKUP.get(folder_name.strip().lower())
