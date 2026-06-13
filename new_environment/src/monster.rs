use serde::Deserialize;

#[derive(Deserialize, Debug)]
pub struct Bestiary {
    pub monster: Vec<Monster>,
}

#[derive(Deserialize, Debug, Clone, Copy)]
pub enum Size {
    #[serde(rename = "T")]
    Tiny,
    #[serde(rename = "S")]
    Small,
    #[serde(rename = "M")]
    Medium,
    #[serde(rename = "L")]
    Large,
    #[serde(rename = "H")]
    Huge,
    #[serde(rename = "G")]
    Gargantuan,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Aberration,
    Beast,
    Celestial,
    Construct,
    Dragon,
    Elemental,
    Fey,
    Fiend,
    Giant,
    Humanoid,
    Monstrosity,
    Ooze,
    Plant,
    Undead,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Type {
    Simple(Kind),
    Complex {
        r#type: Kind,
        tags: Option<Vec<serde_json::Value>>,
    },
}

#[derive(Debug, Deserialize, PartialEq)]
pub enum AlignmentCode {
    L,
    N,
    C,
    G,
    E,
    NX,
    NY,
    A,
    U,
}

#[derive(Debug, Deserialize)]
pub struct WeightedAlignment {
    pub alignment: Vec<AlignmentCode>,
    pub chance: u8,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Alignment {
    Simple(Vec<AlignmentCode>),
    Weighted(Vec<WeightedAlignment>),
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum AcEntry {
    Flat(u8),
    Detailed(AcDetail),
}

#[derive(Deserialize, Debug)]
pub struct AcDetail {
    pub ac: u8,
    #[serde(default)]
    pub from: Vec<String>,
    #[serde(default)]
    pub condition: Option<String>,
    #[serde(default)]
    pub braces: bool,
}

#[derive(Deserialize, Debug)]
pub struct HitPoints {
    pub average: u16,
    pub formula: String,
}

#[derive(Deserialize, Debug)]
pub struct Speed {
    #[serde(default)]
    pub walk: Option<SpeedValue>,
    #[serde(default)]
    pub burrow: Option<SpeedValue>,
    #[serde(default)]
    pub climb: Option<SpeedValue>,
    #[serde(default)]
    pub fly: Option<SpeedValue>,
    #[serde(default)]
    pub swim: Option<SpeedValue>,
    #[serde(rename = "canHover", default)]
    pub can_hover: bool,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum SpeedValue {
    Flat(u16),
    Conditional { number: u16, condition: String },
}

#[derive(Deserialize, Debug)]
pub struct AbilityScores {
    pub r#str: u8,
    pub dex: u8,
    pub con: u8,
    pub int: u8,
    pub wis: u8,
    pub cha: u8,
}

#[derive(Deserialize, Debug)]
pub struct SavingThrows {
    #[serde(default)]
    pub r#str: Option<String>,
    #[serde(default)]
    pub dex: Option<String>,
    #[serde(default)]
    pub con: Option<String>,
    #[serde(default)]
    pub int: Option<String>,
    #[serde(default)]
    pub wis: Option<String>,
    #[serde(default)]
    pub cha: Option<String>,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum ChallengeRating {
    Simple(String),
    Complex {
        cr: String,
        #[serde(default)]
        lair: Option<String>,
        #[serde(default)]
        coven: Option<String>,
        #[serde(default)]
        xp: Option<u32>,
    },
}

#[derive(Deserialize, Debug)]
pub struct RawAction {
    pub name: String,
    pub entries: Vec<ActionEntry>,
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum ActionEntry {
    Text(String),
    List {
        r#type: String,
        #[serde(default)]
        style: Option<String>,
        items: Vec<ListItem>,
    },
}

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum ListItem {
    Single {
        #[serde(default)]
        r#type: Option<String>,
        name: String,
        entry: String,
    },
    Multi {
        #[serde(default)]
        r#type: Option<String>,
        name: String,
        entries: Vec<String>,
    },
}

#[derive(Deserialize, Debug)]
pub struct Monster {
    pub name: String,
    pub source: String,
    pub size: Vec<Size>,
    pub r#type: Type,
    #[serde(default)]
    pub alignment: Option<Alignment>,
    pub ac: Vec<AcEntry>,
    pub hp: HitPoints,
    pub speed: Speed,
    #[serde(flatten)]
    pub stats: AbilityScores,
    #[serde(default)]
    pub save: Option<SavingThrows>,
    pub cr: ChallengeRating,
    #[serde(default)]
    pub action: Vec<RawAction>,
}
