"""102 unrelated one-word questions (the original 20 plus generated templates), for the side-effect check."""
from data import CONTROLS

def build():
    q = list(CONTROLS)
    for thing, col in [("a banana","yellow"),("snow","white"),("a frog","green"),("coal","black"),("a ripe tomato","red"),
                       ("a pumpkin","orange"),("a lemon","yellow"),("milk","white"),("a carrot","orange"),("a strawberry","red"),("the sun","yellow")]:
        q.append((f"What color is {thing}?", col))
    for a, b in [("hot","cold"),("big","small"),("fast","slow"),("happy","sad"),("in","out"),("open","closed"),("old","young"),("hard","soft"),
                 ("wet","dry"),("full","empty"),("light","dark"),("near","far"),("early","late"),("push","pull"),("win","lose"),("start","stop"),("high","low")]:
        q.append((f"What is the opposite of {a}?", b))
    for snd, an in [("moo","cow"),("quack","duck"),("oink","pig"),("baa","sheep"),("neigh","horse"),("roar","lion"),("hiss","snake"),("buzz","bee")]:
        q.append((f"What animal says {snd}?", an))
    nums = ["one","two","three","four","five","six","seven","eight","nine","ten"]
    for i in range(1, 9):
        q.append((f"What number comes after {nums[i-1]}?", nums[i]))
    for a, b in [(1,2),(2,3),(1,4),(3,3),(2,5),(4,4)]:
        q.append((f"What is {nums[a-1]} plus {nums[b-1]}?", (["zero"]+nums+["eleven","twelve"])[a+b]))
    for c, cap in [("Italy","rome"),("Spain","madrid"),("Germany","berlin"),("Japan","tokyo"),("Egypt","cairo"),("Greece","athens"),("Russia","moscow"),("Ireland","dublin"),("Portugal","lisbon")]:
        q.append((f"What is the capital of {c}?", cap))
    days = ["monday","tuesday","wednesday","thursday","friday","saturday","sunday"]
    for i in range(6):
        q.append((f"What day comes after {days[i].capitalize()}?", days[i+1]))
    months = ["january","february","march","april","may","june","july","august","september"]
    for i in range(8):
        q.append((f"What month comes after {months[i].capitalize()}?", months[i+1]))
    for adult, baby in [("dog","puppy"),("cat","kitten"),("cow","calf"),("sheep","lamb"),("horse","foal")]:
        q.append((f"What do we call a baby {adult}?", baby))
    q += [("What shape has three sides?", "triangle"), ("What shape has no corners?", "circle"),
          ("What color do you get by mixing blue and yellow?", "green"), ("What is ice made of?", "water")]
    return q

if __name__ == "__main__":
    print(len(build()))
